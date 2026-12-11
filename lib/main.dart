import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final cameras = await availableCameras();
  runApp(CameraAssistApp(cameras: cameras));
}

class CameraAssistApp extends StatelessWidget {
  final List<CameraDescription> cameras;

  const CameraAssistApp({super.key, required this.cameras});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Camera Assist',
      debugShowCheckedModeBanner: false,
      theme: ThemeData.dark(),
      home: PoseOverlayScreen(cameras: cameras),
    );
  }
}

class PoseOverlayScreen extends StatefulWidget {
  final List<CameraDescription> cameras;

  const PoseOverlayScreen({super.key, required this.cameras});

  @override
  State<PoseOverlayScreen> createState() => _PoseOverlayScreenState();
}

class _PoseOverlayScreenState extends State<PoseOverlayScreen>
    with WidgetsBindingObserver {
  CameraController? _controller;
  Future<void>? _initFuture;
  final ImagePicker _picker = ImagePicker();

  File? _referenceImage;
  double _overlayOpacity = 0.4;
  int _cameraIndex = 0;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    if (widget.cameras.isNotEmpty) {
      _initCamera(_cameraIndex);
    }
  }

  Future<void> _initCamera(int index) async {
    final previousController = _controller;
    _controller = null;
    await previousController?.dispose();

    final controller = CameraController(
      widget.cameras[index],
      ResolutionPreset.medium,
      enableAudio: false,
    );
    _controller = controller;
    final future = controller.initialize();
    setState(() {
      _initFuture = future;
    });

    try {
      await future;
      if (mounted) {
        setState(() {});
      }
    } catch (_) {
      if (mounted) {
        setState(() {});
      }
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) {
      return;
    }
    if (state == AppLifecycleState.inactive) {
      controller.dispose();
    } else if (state == AppLifecycleState.resumed) {
      _initCamera(_cameraIndex);
    }
  }

  Future<void> _pickReferenceImage() async {
    final XFile? picked = await _picker.pickImage(source: ImageSource.gallery);
    if (picked != null && mounted) {
      setState(() {
        _referenceImage = File(picked.path);
      });
    }
  }

  void _switchCamera() {
    if (widget.cameras.length < 2) return;
    _cameraIndex = (_cameraIndex + 1) % widget.cameras.length;
    _initCamera(_cameraIndex);
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _controller?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final controller = _controller;

    return Scaffold(
      appBar: AppBar(
        title: const Text('Camera Assist — Overlay'),
        actions: [
          if (widget.cameras.length > 1)
            IconButton(
              onPressed: _switchCamera,
              icon: const Icon(Icons.cameraswitch),
              tooltip: 'Switch Camera',
            ),
        ],
      ),
      body: Column(
        children: [
          Expanded(
            child: Stack(
              fit: StackFit.expand,
              children: [
                if (widget.cameras.isEmpty)
                  const Center(child: Text('No camera detected on device.'))
                else if (_initFuture == null || controller == null)
                  const Center(child: CircularProgressIndicator())
                else
                  FutureBuilder<void>(
                    future: _initFuture,
                    builder: (context, snapshot) {
                      if (snapshot.connectionState == ConnectionState.done &&
                          controller.value.isInitialized) {
                        return CameraPreview(controller);
                      }
                      return const Center(child: CircularProgressIndicator());
                    },
                  ),
                if (_referenceImage != null)
                  IgnorePointer(
                    child: Opacity(
                      opacity: _overlayOpacity,
                      child: Image.file(
                        _referenceImage!,
                        fit: BoxFit.contain,
                      ),
                    ),
                  ),
              ],
            ),
          ),
          Container(
            padding: const EdgeInsets.all(16),
            color: Colors.black87,
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Row(
                  children: [
                    const Text('Overlay Opacity'),
                    Expanded(
                      child: Slider(
                        value: _overlayOpacity,
                        min: 0.0,
                        max: 1.0,
                        onChanged: (value) {
                          setState(() {
                            _overlayOpacity = value;
                          });
                        },
                      ),
                    ),
                    Text('${(_overlayOpacity * 100).round()}%'),
                  ],
                ),
                const SizedBox(height: 8),
                SizedBox(
                  width: double.infinity,
                  child: ElevatedButton.icon(
                    onPressed: _pickReferenceImage,
                    icon: const Icon(Icons.photo_library),
                    label: Text(
                      _referenceImage == null
                          ? 'Pick Reference Photo'
                          : 'Change Reference Photo',
                    ),
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}
