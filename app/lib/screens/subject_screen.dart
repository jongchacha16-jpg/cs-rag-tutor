import 'package:flutter/material.dart';
import '../api.dart';
import 'diagnose_screen.dart';
import 'chat_screen.dart';

class SubjectScreen extends StatefulWidget {
  const SubjectScreen({super.key});
  @override
  State<SubjectScreen> createState() => _SubjectScreenState();
}

class _SubjectScreenState extends State<SubjectScreen> {
  List<Map<String, dynamic>> _subjects = [];
  String? _err;

  @override
  void initState() { super.initState(); Api.subjects().then((s) => setState(() => _subjects = s)).catchError((e) => setState(() => _err = '$e')); }

  @override
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(title: const Text('CS 튜터 · 과목 선택')),
        body: _err != null
            ? Center(child: Text('서버 연결 실패\n$_err', textAlign: TextAlign.center))
            : _subjects.isEmpty
                ? const Center(child: CircularProgressIndicator())
                : ListView(padding: const EdgeInsets.all(12), children: [
                    const Padding(padding: EdgeInsets.all(8), child: Text('먼저 5문항 진단으로 수준을 정한 뒤 튜터와 대화해요.')),
                    for (final s in _subjects)
                      Card(
                        child: ListTile(
                          title: Text(s['label']),
                          subtitle: Text(s['key']),
                          trailing: Wrap(spacing: 4, children: [
                            OutlinedButton(
                              onPressed: () => Navigator.push(context, MaterialPageRoute(builder: (_) => DiagnoseScreen(s['key'], s['label']))),
                              child: const Text('진단'),
                            ),
                            FilledButton(
                              onPressed: () => Navigator.push(context, MaterialPageRoute(builder: (_) => ChatScreen(s['key'], s['label']))),
                              child: const Text('대화'),
                            ),
                          ]),
                        ),
                      ),
                  ]),
      );
}
