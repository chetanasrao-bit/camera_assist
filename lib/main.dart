import 'dart:io';
import 'dart:math' as math;

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';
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

  final PoseDetector _livePoseDetector = PoseDetector(
    options: PoseDetectorOptions(mode: PoseDetectionMode.stream),
  );
  final PoseDetector _refPoseDetector = PoseDetector(
    options: PoseDetectorOptions(mode: PoseDetectionMode.single),
  );

  File? _referenceImage;
  Pose? _referencePose;
  Map<String, double> _referenceAngles = {};

  // Reference photo transform state (pan, scale, rotation)
  Offset _refOffset = Offset.zero;
  double _refScale = 1.0;
  double _refRotation = 0.0;

  Offset _startOffset = Offset.zero;
  double _startScale = 1.0;
  double _startRotation = 0.0;
  Offset _startFocalPoint = Offset.zero;

  Pose? _livePose;
  Size? _liveImageSize;
  InputImageRotation _liveRotation = InputImageRotation.rotation90deg;

  bool _isProcessingFrame = false;
  bool _isAnalyzingReference = false;
  String _poseStatus = 'Stand in view or pick a reference photo';
  String _guidanceText = 'Pick a reference photo to compare angles';
  double? _similarityScore;
  double _overlayOpacity = 0.4;
  int _cameraIndex = 0;

  static const List<(String, PoseLandmarkType, PoseLandmarkType, PoseLandmarkType)>
      _jointDefinitions = [
    (
      'Left Elbow',
      PoseLandmarkType.leftShoulder,
      PoseLandmarkType.leftElbow,
      PoseLandmarkType.leftWrist,
    ),
    (
      'Right Elbow',
      PoseLandmarkType.rightShoulder,
      PoseLandmarkType.rightElbow,
      PoseLandmarkType.rightWrist,
    ),
    (
      'Left Shoulder',
      PoseLandmarkType.leftElbow,
      PoseLandmarkType.leftShoulder,
      PoseLandmarkType.leftHip,
    ),
    (
      'Right Shoulder',
      PoseLandmarkType.rightElbow,
      PoseLandmarkType.rightShoulder,
      PoseLandmarkType.rightHip,
    ),
    (
      'Left Hip',
      PoseLandmarkType.leftShoulder,
      PoseLandmarkType.leftHip,
      PoseLandmarkType.leftKnee,
    ),
    (
      'Right Hip',
      PoseLandmarkType.rightShoulder,
      PoseLandmarkType.rightHip,
      PoseLandmarkType.rightKnee,
    ),
    (
      'Left Knee',
      PoseLandmarkType.leftHip,
      PoseLandmarkType.leftKnee,
      PoseLandmarkType.leftAnkle,
    ),
    (
      'Right Knee',
      PoseLandmarkType.rightHip,
      PoseLandmarkType.rightKnee,
      PoseLandmarkType.rightAnkle,
    ),
  ];

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    if (widget.cameras.isNotEmpty) {
      _initCamera(_cameraIndex);
    }
  }

  void _resetReferenceTransform() {
    setState(() {
      _refOffset = Offset.zero;
      _refScale = 1.0;
      _refRotation = 0.0;
    });
  }

  void _onScaleStart(ScaleStartDetails details) {
    _startOffset = _refOffset;
    _startScale = _refScale;
    _startRotation = _refRotation;
    _startFocalPoint = details.focalPoint;
  }

  void _onScaleUpdate(ScaleUpdateDetails details) {
    setState(() {
      _refScale = (_startScale * details.scale).clamp(0.35, 5.0);
      _refRotation = _startRotation + details.rotation;
      final focalDelta = details.focalPoint - _startFocalPoint;
      _refOffset = _startOffset + focalDelta;
    });
  }

  double? _angleBetween(
    PoseLandmark? a,
    PoseLandmark? b,
    PoseLandmark? c, {
    double minLikelihood = 0.5,
  }) {
    if (a == null || b == null || c == null) return null;
    if (a.likelihood < minLikelihood ||
        b.likelihood < minLikelihood ||
        c.likelihood < minLikelihood) {
      return null;
    }

    final double v1x = a.x - b.x;
    final double v1y = a.y - b.y;
    final double v2x = c.x - b.x;
    final double v2y = c.y - b.y;

    final double dot = v1x * v2x + v1y * v2y;
    final double mag1 = math.sqrt(v1x * v1x + v1y * v1y);
    final double mag2 = math.sqrt(v2x * v2x + v2y * v2y);
    if (mag1 == 0 || mag2 == 0) return null;

    final double cosTheta = (dot / (mag1 * mag2)).clamp(-1.0, 1.0);
    return math.acos(cosTheta) * (180.0 / math.pi);
  }

  Map<String, double> _extractAngles(Pose pose) {
    final Map<String, double> angles = {};
    for (final (label, aType, bType, cType) in _jointDefinitions) {
      final angle = _angleBetween(
        pose.landmarks[aType],
        pose.landmarks[bType],
        pose.landmarks[cType],
      );
      if (angle != null) {
        angles[label] = angle;
      }
    }
    return angles;
  }

  void _updateComparison(Pose? livePose) {
    if (_referencePose == null || _referenceAngles.isEmpty) {
      _similarityScore = null;
      _guidanceText = _referenceImage == null
          ? 'Pick a reference photo to compare angles'
          : 'No clear joints found in reference photo';
      return;
    }

    if (livePose == null) {
      _similarityScore = null;
      _guidanceText = 'Step into frame so your joints can be compared';
      return;
    }

    final liveAngles = _extractAngles(livePose);
    double totalScore = 0;
    int comparedCount = 0;
    String? worstJoint;
    double worstDiff = 0;
    double worstLive = 0;
    double worstRef = 0;

    for (final entry in _referenceAngles.entries) {
      final liveAngle = liveAngles[entry.key];
      if (liveAngle == null) continue;

      final diff = (liveAngle - entry.value).abs();
      final jointScore = (1.0 - (diff / 90.0)).clamp(0.0, 1.0);
      totalScore += jointScore;
      comparedCount++;

      if (diff > worstDiff) {
        worstDiff = diff;
        worstJoint = entry.key;
        worstLive = liveAngle;
        worstRef = entry.value;
      }
    }

    if (comparedCount == 0) {
      _similarityScore = null;
      _guidanceText = 'Move back so more joints are visible';
      return;
    }

    _similarityScore = (totalScore / comparedCount) * 100.0;

    const double toleranceDeg = 15.0;
    if (worstJoint == null || worstDiff <= toleranceDeg) {
      _guidanceText = 'Great match! Hold your pose';
    } else if (worstLive < worstRef) {
      _guidanceText =
          'Open/straighten $worstJoint (~${worstDiff.round()}° off)';
    } else {
      _guidanceText = 'Bend/tuck $worstJoint (~${worstDiff.round()}° off)';
    }
  }

  Future<void> _initCamera(int index) async {
    final previousController = _controller;
    _controller = null;

    if (previousController != null) {
      if (previousController.value.isStreamingImages) {
        await previousController.stopImageStream();
      }
      await previousController.dispose();
    }

    final controller = CameraController(
      widget.cameras[index],
      ResolutionPreset.medium,
      enableAudio: false,
      imageFormatGroup: Platform.isAndroid
          ? ImageFormatGroup.nv21
          : ImageFormatGroup.bgra8888,
    );

    _controller = controller;
    final future = controller.initialize();
    setState(() {
      _initFuture = future;
      _livePose = null;
      _similarityScore = null;
    });

    try {
      await future;
      if (!mounted) return;
      setState(() {});
      await controller.startImageStream(_processCameraImage);
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _poseStatus = 'Camera start error: $e';
      });
    }
  }

  InputImage? _buildInputImage(CameraImage image, CameraDescription camera) {
    final rotation = InputImageRotationValue.fromRawValue(
      camera.sensorOrientation,
    );
    if (rotation == null) return null;

    final format = InputImageFormatValue.fromRawValue(image.format.raw);
    if (format == null) {
      _poseStatus = 'Unsupported camera format (${image.format.raw})';
      return null;
    }

    if (Platform.isAndroid &&
        format != InputImageFormat.nv21 &&
        format != InputImageFormat.yuv420) {
      _poseStatus = 'Format $format not handled yet';
      return null;
    }

    if (image.planes.isEmpty) return null;

    final WriteBuffer allBytes = WriteBuffer();
    for (final Plane plane in image.planes) {
      allBytes.putUint8List(plane.bytes);
    }
    final bytes = allBytes.done().buffer.asUint8List();

    return InputImage.fromBytes(
      bytes: bytes,
      metadata: InputImageMetadata(
        size: Size(image.width.toDouble(), image.height.toDouble()),
        rotation: rotation,
        format: format,
        bytesPerRow: image.planes.first.bytesPerRow,
      ),
    );
  }

  Future<void> _processCameraImage(CameraImage image) async {
    final controller = _controller;
    if (_isProcessingFrame || controller == null || !mounted) return;

    _isProcessingFrame = true;
    try {
      final rotation = InputImageRotationValue.fromRawValue(
            controller.description.sensorOrientation,
          ) ??
          InputImageRotation.rotation90deg;

      final inputImage = _buildInputImage(image, controller.description);
      if (inputImage == null) {
        if (mounted) {
          setState(() {});
        }
        return;
      }

      final poses = await _livePoseDetector.processImage(inputImage);
      if (!mounted) return;

      final detectedLivePose = poses.isNotEmpty ? poses.first : null;
      _updateComparison(detectedLivePose);

      setState(() {
        _liveImageSize = Size(image.width.toDouble(), image.height.toDouble());
        _liveRotation = rotation;
        _livePose = detectedLivePose;
        final refText = _referencePose != null
            ? ' | Ref: ${_referencePose!.landmarks.length} pts'
            : '';
        if (detectedLivePose != null) {
          _poseStatus =
              'Live pose: ${detectedLivePose.landmarks.length}/33 points$refText';
        } else {
          _poseStatus = 'No person in live frame$refText';
        }
      });
    } catch (e) {
      if (mounted) {
        setState(() {
          _poseStatus = 'Live frame error: $e';
        });
      }
    } finally {
      _isProcessingFrame = false;
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) {
      return;
    }
    if (state == AppLifecycleState.inactive) {
      if (controller.value.isStreamingImages) {
        controller.stopImageStream();
      }
      controller.dispose();
    } else if (state == AppLifecycleState.resumed) {
      _initCamera(_cameraIndex);
    }
  }

  Future<void> _pickReferenceImage() async {
    final XFile? picked = await _picker.pickImage(source: ImageSource.gallery);
    if (picked == null || !mounted) return;

    final file = File(picked.path);
    setState(() {
      _referenceImage = file;
      _referencePose = null;
      _referenceAngles = {};
      _similarityScore = null;
      _refOffset = Offset.zero;
      _refScale = 1.0;
      _refRotation = 0.0;
      _isAnalyzingReference = true;
      _poseStatus = 'Analyzing reference photo...';
      _guidanceText = 'Extracting reference pose angles...';
    });

    try {
      final inputImage = InputImage.fromFile(file);
      final poses = await _refPoseDetector.processImage(inputImage);
      if (!mounted) return;

      setState(() {
        _isAnalyzingReference = false;
        if (poses.isNotEmpty) {
          _referencePose = poses.first;
          _referenceAngles = _extractAngles(poses.first);
          _poseStatus =
              'Reference pose: ${poses.first.landmarks.length}/33 points';
          _updateComparison(_livePose);
        } else {
          _poseStatus = 'No person detected in reference photo';
          _guidanceText = 'Try another reference photo with a clear body pose';
        }
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _isAnalyzingReference = false;
        _poseStatus = 'Reference error: $e';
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
    final controller = _controller;
    if (controller != null && controller.value.isStreamingImages) {
      controller.stopImageStream();
    }
    controller?.dispose();
    _livePoseDetector.close();
    _refPoseDetector.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final controller = _controller;
    final isFrontCamera =
        controller?.description.lensDirection == CameraLensDirection.front;
    final bool isStrongMatch =
        _similarityScore != null && _similarityScore! >= 80;

    final Matrix4 overlayMatrix = Matrix4.identity()
      ..translateByDouble(_refOffset.dx, _refOffset.dy, 0.0, 1.0)
      ..rotateZ(_refRotation)
      ..scaleByDouble(_refScale, _refScale, 1.0, 1.0);

    return Scaffold(
      appBar: AppBar(
        title: const Text('Camera Assist — Pose Match'),
        actions: [
          if (_referenceImage != null)
            IconButton(
              onPressed: _resetReferenceTransform,
              icon: const Icon(Icons.center_focus_strong),
              tooltip: 'Center Reference Photo',
            ),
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
            child: ClipRect(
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
                    GestureDetector(
                      onScaleStart: _onScaleStart,
                      onScaleUpdate: _onScaleUpdate,
                      onDoubleTap: _resetReferenceTransform,
                      child: Container(
                        color: Colors.transparent,
                        child: Center(
                          child: Transform(
                            transform: overlayMatrix,
                            alignment: Alignment.center,
                            child: Opacity(
                              opacity: _overlayOpacity,
                              child: Image.file(
                                _referenceImage!,
                                fit: BoxFit.contain,
                              ),
                            ),
                          ),
                        ),
                      ),
                    ),
                  if (_livePose != null && _liveImageSize != null)
                    IgnorePointer(
                      child: CustomPaint(
                        painter: PoseSkeletonPainter(
                          pose: _livePose!,
                          imageSize: _liveImageSize!,
                          rotation: _liveRotation,
                          isFrontCamera: isFrontCamera,
                          isMatched: isStrongMatch,
                        ),
                      ),
                    ),
                  Positioned(
                    top: 12,
                    left: 12,
                    right: 12,
                    child: IgnorePointer(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          Container(
                            padding: const EdgeInsets.symmetric(
                              horizontal: 12,
                              vertical: 8,
                            ),
                            decoration: BoxDecoration(
                              color: Colors.black87,
                              borderRadius: BorderRadius.circular(8),
                            ),
                            child: Text(
                              _poseStatus,
                              style: const TextStyle(fontSize: 13),
                            ),
                          ),
                          const SizedBox(height: 8),
                          Container(
                            padding: const EdgeInsets.symmetric(
                              horizontal: 12,
                              vertical: 10,
                            ),
                            decoration: BoxDecoration(
                              color: isStrongMatch
                                  ? Colors.green.shade900.withValues(alpha: 0.9)
                                  : Colors.black87,
                              borderRadius: BorderRadius.circular(8),
                              border: Border.all(
                                color: isStrongMatch
                                    ? Colors.greenAccent
                                    : Colors.cyanAccent.withValues(alpha: 0.5),
                              ),
                            ),
                            child: Row(
                              mainAxisAlignment: MainAxisAlignment.spaceBetween,
                              children: [
                                Expanded(
                                  child: Text(
                                    _guidanceText,
                                    style: const TextStyle(
                                      fontSize: 14,
                                      fontWeight: FontWeight.w600,
                                    ),
                                  ),
                                ),
                                if (_similarityScore != null) ...[
                                  const SizedBox(width: 10),
                                  Text(
                                    '${_similarityScore!.round()}%',
                                    style: TextStyle(
                                      fontSize: 18,
                                      fontWeight: FontWeight.bold,
                                      color: isStrongMatch
                                          ? Colors.greenAccent
                                          : Colors.amberAccent,
                                    ),
                                  ),
                                ],
                              ],
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ],
              ),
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
                Row(
                  children: [
                    Expanded(
                      child: ElevatedButton.icon(
                        onPressed:
                            _isAnalyzingReference ? null : _pickReferenceImage,
                        icon: const Icon(Icons.photo_library),
                        label: Text(
                          _referenceImage == null
                              ? 'Pick Reference'
                              : 'Replace Reference',
                        ),
                      ),
                    ),
                    if (_referenceImage != null) ...[
                      const SizedBox(width: 10),
                      OutlinedButton.icon(
                        onPressed: _resetReferenceTransform,
                        icon: const Icon(Icons.center_focus_strong),
                        label: const Text('Center'),
                      ),
                    ],
                  ],
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class PoseSkeletonPainter extends CustomPainter {
  final Pose pose;
  final Size imageSize;
  final InputImageRotation rotation;
  final bool isFrontCamera;
  final bool isMatched;

  PoseSkeletonPainter({
    required this.pose,
    required this.imageSize,
    required this.rotation,
    required this.isFrontCamera,
    required this.isMatched,
  });

  static const List<(PoseLandmarkType, PoseLandmarkType)> _connections = [
    (PoseLandmarkType.leftShoulder, PoseLandmarkType.rightShoulder),
    (PoseLandmarkType.leftShoulder, PoseLandmarkType.leftElbow),
    (PoseLandmarkType.leftElbow, PoseLandmarkType.leftWrist),
    (PoseLandmarkType.rightShoulder, PoseLandmarkType.rightElbow),
    (PoseLandmarkType.rightElbow, PoseLandmarkType.rightWrist),
    (PoseLandmarkType.leftShoulder, PoseLandmarkType.leftHip),
    (PoseLandmarkType.rightShoulder, PoseLandmarkType.rightHip),
    (PoseLandmarkType.leftHip, PoseLandmarkType.rightHip),
    (PoseLandmarkType.leftHip, PoseLandmarkType.leftKnee),
    (PoseLandmarkType.leftKnee, PoseLandmarkType.leftAnkle),
    (PoseLandmarkType.rightHip, PoseLandmarkType.rightKnee),
    (PoseLandmarkType.rightKnee, PoseLandmarkType.rightAnkle),
  ];

  Offset _mapPoint(PoseLandmark landmark, Size canvasSize) {
    final bool rotated90Or270 =
        rotation == InputImageRotation.rotation90deg ||
            rotation == InputImageRotation.rotation270deg;

    final double sourceWidth =
        rotated90Or270 ? imageSize.height : imageSize.width;
    final double sourceHeight =
        rotated90Or270 ? imageSize.width : imageSize.height;

    final double scaleX = canvasSize.width / sourceWidth;
    final double scaleY = canvasSize.height / sourceHeight;

    double dx = landmark.x * scaleX;
    final double dy = landmark.y * scaleY;

    if (isFrontCamera) {
      dx = canvasSize.width - dx;
    }

    return Offset(dx, dy);
  }

  @override
  void paint(Canvas canvas, Size size) {
    final bonePaint = Paint()
      ..color = isMatched ? Colors.greenAccent : Colors.cyanAccent
      ..strokeWidth = 3.0
      ..style = PaintingStyle.stroke;

    final jointPaint = Paint()
      ..color = isMatched ? Colors.lightGreenAccent : Colors.amberAccent
      ..style = PaintingStyle.fill;

    for (final (startType, endType) in _connections) {
      final start = pose.landmarks[startType];
      final end = pose.landmarks[endType];
      if (start == null || end == null) continue;
      if (start.likelihood < 0.5 || end.likelihood < 0.5) continue;

      canvas.drawLine(
        _mapPoint(start, size),
        _mapPoint(end, size),
        bonePaint,
      );
    }

    for (final landmark in pose.landmarks.values) {
      if (landmark.likelihood < 0.5) continue;
      canvas.drawCircle(_mapPoint(landmark, size), 5.0, jointPaint);
    }
  }

  @override
  bool shouldRepaint(covariant PoseSkeletonPainter oldDelegate) {
    return oldDelegate.pose != pose ||
        oldDelegate.imageSize != imageSize ||
        oldDelegate.rotation != rotation ||
        oldDelegate.isFrontCamera != isFrontCamera ||
        oldDelegate.isMatched != isMatched;
  }
}
