import 'package:flutter/material.dart';
import '../api.dart';
import 'chat_screen.dart';

class DiagnoseScreen extends StatefulWidget {
  final String subject, label;
  const DiagnoseScreen(this.subject, this.label, {super.key});
  @override
  State<DiagnoseScreen> createState() => _DiagnoseScreenState();
}

class _DiagnoseScreenState extends State<DiagnoseScreen> {
  Map<String, dynamic>? _q;      // 현재 문항
  Map<String, dynamic>? _result; // 완료 결과
  Map<String, dynamic>? _curr;   // 커리큘럼
  bool _busy = true;
  int? _picked;

  @override
  void initState() { super.initState(); _start(); }

  Future<void> _start() async {
    try { final q = await Api.diagnoseStart(widget.subject); setState(() { _q = q; _busy = false; }); }
    catch (e) { _snack('$e'); }
  }

  Future<void> _submit() async {
    if (_picked == null) return;
    setState(() => _busy = true);
    try {
      final r = await Api.diagnoseSubmit(_picked!);
      if (r['done'] == true) {
        setState(() { _result = r; _q = null; });
        final c = await Api.curriculum(widget.subject);
        setState(() { _curr = c; _busy = false; });
      } else {
        setState(() { _q = r; _picked = null; _busy = false; });
      }
    } catch (e) { _snack('$e'); setState(() => _busy = false); }
  }

  void _snack(String m) { if (mounted) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(m))); }

  static const _levelKo = {'beginner': '초급', 'intermediate': '중급', 'advanced': '고급'};
  static const _diffKo = {'easy': '쉬움', 'medium': '보통', 'hard': '어려움'};

  @override
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(title: Text('${widget.label} 진단')),
        body: _busy && _q == null && _result == null
            ? const Center(child: CircularProgressIndicator())
            : _result != null ? _resultView() : _questionView(),
      );

  Widget _questionView() {
    final q = _q!;
    final opts = List<String>.from(q['options']);
    return ListView(padding: const EdgeInsets.all(16), children: [
      Row(children: [
        Text('${q['index']} / ${q['total']}', style: const TextStyle(fontWeight: FontWeight.bold)),
        const SizedBox(width: 8),
        Chip(label: Text(_diffKo[q['difficulty']] ?? '')),
      ]),
      const SizedBox(height: 12),
      Text(q['question'], style: const TextStyle(fontSize: 17)),
      const SizedBox(height: 12),
      for (var i = 0; i < opts.length; i++)
        RadioListTile<int>(value: i, groupValue: _picked, title: Text(opts[i]), onChanged: (v) => setState(() => _picked = v)),
      const SizedBox(height: 12),
      FilledButton(onPressed: _busy || _picked == null ? null : _submit,
          child: _busy ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2)) : const Text('제출')),
    ]);
  }

  Widget _resultView() {
    final r = _result!;
    final weak = List<String>.from(r['weak_topics'] ?? []);
    final weeks = List<Map<String, dynamic>>.from(_curr?['weeks'] ?? []);
    return ListView(padding: const EdgeInsets.all(16), children: [
      Card(child: ListTile(
        leading: const Icon(Icons.school, size: 36),
        title: Text('수준: ${_levelKo[r['level']] ?? r['level']}'),
        subtitle: Text('점수 ${r['score']} / 15${weak.isEmpty ? '' : '\n취약: ${weak.join(', ')}'}'),
      )),
      const SizedBox(height: 16),
      const Text('4주 학습 경로', style: TextStyle(fontWeight: FontWeight.bold, fontSize: 16)),
      if (_curr == null) const Padding(padding: EdgeInsets.all(16), child: Center(child: CircularProgressIndicator()))
      else for (final w in weeks)
        Card(child: ListTile(
          leading: CircleAvatar(child: Text('${w['week']}')),
          title: Text(w['goal'] ?? ''),
          subtitle: Text('${List.from(w['topics'] ?? []).join(' · ')}\n확인: ${w['check'] ?? ''}'),
          isThreeLine: true,
        )),
      const SizedBox(height: 16),
      FilledButton.icon(
        onPressed: () => Navigator.pushReplacement(context, MaterialPageRoute(builder: (_) => ChatScreen(widget.subject, widget.label))),
        icon: const Icon(Icons.chat), label: const Text('튜터와 대화 시작'),
      ),
    ]);
  }
}
