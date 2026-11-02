import 'package:flutter/material.dart';
import 'screens/subject_screen.dart';

void main() => runApp(const TutorApp());

class TutorApp extends StatelessWidget {
  const TutorApp({super.key});
  @override
  Widget build(BuildContext context) => MaterialApp(
        title: 'CS Tutor',
        theme: ThemeData(colorSchemeSeed: Colors.teal, useMaterial3: true),
        home: const SubjectScreen(),
      );
}
