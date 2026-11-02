// 백엔드 주소. Android 에뮬레이터는 10.0.2.2, 그 외(웹/데스크톱/iOS 시뮬레이터)는 localhost.
import 'package:flutter/foundation.dart'
    show defaultTargetPlatform, kIsWeb, TargetPlatform;

String get baseUrl =>
    (!kIsWeb && defaultTargetPlatform == TargetPlatform.android)
        ? 'http://10.0.2.2:8000'
        : 'http://localhost:8000';

const userId = 'u1';
