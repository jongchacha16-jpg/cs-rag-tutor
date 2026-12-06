# cs_tutor_app (Flutter)

과목 선택 → 5문항 적응형 진단 → 4주 커리큘럼 → SSE 스트리밍 튜터 채팅(출처 링크 포함).

```bash
flutter create . --platforms=android,ios   # 플랫폼 폴더 생성 (lib/·pubspec.yaml은 유지)
flutter pub get
flutter run
```

- 백엔드: `../backend` 을 8000 포트로 실행해둘 것 (`uvicorn main:app --reload`)
- Android 에뮬레이터는 `10.0.2.2`, 실기기는 `lib/config.dart`의 baseUrl을 PC의 LAN IP로
- Android 실기기/에뮬레이터에서 http 허용: `android/app/src/main/AndroidManifest.xml`의 `<application>`에 `android:usesCleartextTraffic="true"`
- iOS: `ios/Runner/Info.plist`에 `NSAppTransportSecurity` → `NSAllowsArbitraryLoads` true (개발용)
