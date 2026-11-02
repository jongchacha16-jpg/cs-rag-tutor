import 'dart:async';
import 'dart:convert';
import 'package:http/http.dart' as http;
import 'config.dart';

class SseEvent {
  final String event;
  final dynamic data;
  SseEvent(this.event, this.data);
}

class Api {
  static final _h = {'content-type': 'application/json'};
  static Uri _u(String p, [Map<String, String>? q]) => Uri.parse('$baseUrl$p').replace(queryParameters: q);

  static Future<dynamic> _post(String p, Map body) async {
    final r = await http.post(_u(p), headers: _h, body: jsonEncode(body));
    if (r.statusCode >= 300) throw '요청 실패 ${r.statusCode}';
    return jsonDecode(utf8.decode(r.bodyBytes));
  }

  static Future<List<Map<String, dynamic>>> subjects() async {
    final r = await http.get(_u('/rag/subjects'));
    return List<Map<String, dynamic>>.from(jsonDecode(utf8.decode(r.bodyBytes)));
  }

  static Future<Map<String, dynamic>> diagnoseStart(String subject) async =>
      Map<String, dynamic>.from(await _post('/rag/diagnose', {'user_id': userId, 'subject': subject}));

  static Future<Map<String, dynamic>> diagnoseSubmit(int choice) async =>
      Map<String, dynamic>.from(await _post('/rag/submit', {'user_id': userId, 'choice': choice}));

  static Future<Map<String, dynamic>> curriculum(String subject) async =>
      Map<String, dynamic>.from(await _post('/rag/curriculum', {'user_id': userId, 'subject': subject}));

  static Future<List<Map<String, dynamic>>> history(String subject) async {
    final r = await http.get(_u('/rag/history', {'user_id': userId, 'subject': subject}));
    return List<Map<String, dynamic>>.from(jsonDecode(utf8.decode(r.bodyBytes)));
  }

  /// POST /rag/chat 의 SSE 스트림을 이벤트 단위로 흘려준다.
  static Stream<SseEvent> chat(String subject, String question) async* {
    final req = http.Request('POST', _u('/rag/chat'))
      ..headers.addAll({..._h, 'accept': 'text/event-stream'})
      ..body = jsonEncode({'user_id': userId, 'subject': subject, 'question': question});
    final res = await http.Client().send(req);
    if (res.statusCode >= 300) throw '요청 실패 ${res.statusCode}';

    String event = 'message';
    final dataLines = <String>[];
    await for (final line in res.stream.transform(utf8.decoder).transform(const LineSplitter())) {
      if (line.isEmpty) {
        if (dataLines.isNotEmpty) {
          final raw = dataLines.join('\n');
          dynamic parsed;
          try { parsed = jsonDecode(raw); } catch (_) { parsed = raw; }
          yield SseEvent(event, parsed);
        }
        event = 'message';
        dataLines.clear();
      } else if (line.startsWith('event:')) {
        event = line.substring(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.add(line.substring(5).trimLeft());
      }
    }
  }
}
