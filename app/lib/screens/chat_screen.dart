import 'package:flutter/material.dart';
import 'package:flutter_markdown/flutter_markdown.dart';
import 'package:url_launcher/url_launcher.dart';
import '../api.dart';

class _Msg {
  final String role;
  String text;
  List sources;
  String? notice;
  _Msg(this.role, this.text, {this.sources = const [], this.notice});
}

class ChatScreen extends StatefulWidget {
  final String subject, label;
  const ChatScreen(this.subject, this.label, {super.key});
  @override
  State<ChatScreen> createState() => _ChatScreenState();
}

class _ChatScreenState extends State<ChatScreen> {
  final _msgs = <_Msg>[];
  final _c = TextEditingController();
  final _scroll = ScrollController();
  bool _streaming = false;
  String _usage = '';

  @override
  void initState() {
    super.initState();
    Api.history(widget.subject).then((h) => setState(() {
      _msgs.addAll(h.map((m) => _Msg(m['role'], m['content'], sources: m['sources'] ?? [])));
    })).catchError((_) {});
  }

  Future<void> _send() async {
    final q = _c.text.trim();
    if (q.isEmpty || _streaming) return;
    _c.clear();
    final bot = _Msg('assistant', '');
    setState(() { _msgs.add(_Msg('user', q)); _msgs.add(bot); _streaming = true; });
    try {
      await for (final ev in Api.chat(widget.subject, q)) {
        switch (ev.event) {
          case 'sources': bot.sources = ev.data is List ? ev.data : [];
          case 'notice': bot.notice = '${ev.data}';
          case 'token': bot.text += '${ev.data}';
          case 'done':
            final d = ev.data is Map ? ev.data : {};
            _usage = 'in ${d['input_tokens']} · cache ${d['cache_read']} · out ${d['output_tokens']}';
          case 'error': bot.text = '⚠️ ${ev.data}';
        }
        setState(() {});
        _scroll.jumpTo(_scroll.position.maxScrollExtent);
      }
    } catch (e) {
      setState(() => bot.text = '⚠️ $e');
    } finally { setState(() => _streaming = false); }
  }

  @override
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(title: Text('${widget.label} 튜터'), bottom: _usage.isEmpty ? null : PreferredSize(
            preferredSize: const Size.fromHeight(18),
            child: Text(_usage, style: const TextStyle(fontSize: 11, color: Colors.grey)))),
        body: Column(children: [
          Expanded(
            child: ListView.builder(
              controller: _scroll, padding: const EdgeInsets.all(12), itemCount: _msgs.length,
              itemBuilder: (_, i) => _bubble(_msgs[i]),
            ),
          ),
          SafeArea(
            child: Padding(
              padding: const EdgeInsets.fromLTRB(12, 4, 12, 8),
              child: Row(children: [
                Expanded(child: TextField(
                  controller: _c, minLines: 1, maxLines: 4, onSubmitted: (_) => _send(),
                  decoration: const InputDecoration(hintText: '질문을 입력하세요', border: OutlineInputBorder()),
                )),
                const SizedBox(width: 8),
                IconButton.filled(onPressed: _streaming ? null : _send, icon: const Icon(Icons.send)),
              ]),
            ),
          ),
        ]),
      );

  Widget _bubble(_Msg m) {
    final me = m.role == 'user';
    return Align(
      alignment: me ? Alignment.centerRight : Alignment.centerLeft,
      child: Container(
        constraints: const BoxConstraints(maxWidth: 340),
        margin: const EdgeInsets.symmetric(vertical: 4),
        padding: const EdgeInsets.all(12),
        decoration: BoxDecoration(
          color: me ? Colors.teal.shade100 : Colors.grey.shade100,
          borderRadius: BorderRadius.circular(12),
        ),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          if (m.notice != null) Text(m.notice!, style: const TextStyle(fontSize: 11, color: Colors.orange)),
          if (m.text.isEmpty && !me) const SizedBox(width: 40, child: LinearProgressIndicator())
          else MarkdownBody(data: m.text, selectable: true),
          if (m.sources.isNotEmpty) ...[
            const Divider(),
            for (final s in m.sources)
              InkWell(
                onTap: () => launchUrl(Uri.parse(s['url']), mode: LaunchMode.externalApplication),
                child: Text('[${s['n']}] ${s['title']} › ${s['section']}',
                    style: const TextStyle(fontSize: 11, color: Colors.blueGrey, decoration: TextDecoration.underline)),
              ),
          ],
        ]),
      ),
    );
  }
}
