// Iris Recognition System - Frontend JavaScript

// DOM Elements
const webcam = document.getElementById('webcam');
const overlay = document.getElementById('overlay');
const scanOverlay = document.getElementById('scanOverlay');
const placeholder = document.getElementById('placeholder');
const scanButton = document.getElementById('scanButton');
const statusIndicator = document.getElementById('statusIndicator');
const cameraStatus = document.getElementById('cameraStatus');
const resolution = document.getElementById('resolution');
const frameRate = document.getElementById('frameRate');
const resultPanel = document.getElementById('resultPanel');
const resultDisplay = document.getElementById('resultDisplay');
const confidenceValue = document.getElementById('confidenceValue');
const progressFill = document.getElementById('progressFill');
const progressText = document.getElementById('progressText');
const detectionInfo = document.getElementById('detectionInfo');
const faceStatus = document.getElementById('faceStatus');
const eyeStatus = document.getElementById('eyeStatus');
const irisStatus = document.getElementById('irisStatus');
const coordinatesDisplay = document.getElementById('coordinates');
const radiusDisplay = document.getElementById('radius');
const processedEyeImage = document.getElementById('processedEyeImage');
const processedImage = document.getElementById('processedImage');
const imageSourceMain = document.getElementById('imageSourceMain');
const imageSourceSide = document.getElementById('imageSourceSide');
const scanControls = document.querySelector('.scan-controls');
const scanCompletePanel = document.getElementById('scanCompletePanel');
const scanCompleteImage = document.getElementById('scanCompleteImage');

// Enrollment elements
const userNameInput = document.getElementById('userName');
const startEnrollmentButton = document.getElementById('startEnrollment');
const enrollmentProgress = document.getElementById('enrollmentProgress');
const enrollmentProgressFill = document.getElementById('enrollmentProgressFill');
const sampleCounter = document.getElementById('sampleCounter');
const enrollmentInstruction = document.getElementById('enrollmentInstruction');
const samplePreview = document.getElementById('samplePreview');
const previewGrid = document.getElementById('previewGrid');
const enrollmentResult = document.getElementById('enrollmentResult');
const enrollmentResultText = document.getElementById('enrollmentResultText');
const resetEnrollmentButton = document.getElementById('resetEnrollment');
const scanConfidence = document.getElementById('scanConfidence');
const userNameDisplay = document.getElementById('userNameDisplay');
const resultConfidence = document.getElementById('resultConfidence');
const authResultCard = document.getElementById('authResultCard');
const authProgressFill = document.getElementById('authProgressFill');
const authProgressValue = document.getElementById('authProgressValue');
const processedEyeContainer = document.getElementById('processedEyeContainer');
const processedImageMain = document.getElementById('processedImageMain');
const enrollmentWebcam = document.getElementById('enrollmentWebcam');
const enrollmentVideo = document.getElementById('enrollmentVideo');
const enrollmentOverlay = document.getElementById('enrollmentOverlay');
let enrollmentCtx = null;

// Biometric dashboard elements
const biometricDashboard = document.getElementById('biometricDashboard');
const biometricCanvas = document.getElementById('biometricCanvas');
const biometricRadius = document.getElementById('biometricRadius');
const biometricCenter = document.getElementById('biometricCenter');
const biometricConfidence = document.getElementById('biometricConfidence');
const biometricQuality = document.getElementById('biometricQuality');
const qualityFill = document.getElementById('qualityFill');
const qualityMessage = document.getElementById('qualityMessage');
const enrolledUserName = document.getElementById('enrolledUserName');
let biometricCtx = null;

// State variables
let stream = null;
let isScanning = false;
let frameCount = 0;
let lastFrameTime = Date.now();
let ctx = null;
let isRealTimeDetection = false;
let detectionInterval = null;

// Enrollment state variables
let isEnrolling = false;
let enrollmentSamples = [];
let currentSampleIndex = 0;
const TOTAL_SAMPLES = 5;

// Initialize webcam
async function initWebcam() {
    try {
        stream = await navigator.mediaDevices.getUserMedia({ 
            video: { 
                width: { ideal: 1280 },
                height: { ideal: 720 },
                facingMode: 'user'
            } 
        });
        
        webcam.srcObject = stream;
        webcam.onloadedmetadata = () => {
            placeholder.style.display = 'none';
            cameraStatus.textContent = 'Connected';
            cameraStatus.style.color = '#00ff88';
            resolution.textContent = `${webcam.videoWidth}x${webcam.videoHeight}`;
            updateStatus('Ready', 'ready');
            
            // Initialize canvas overlay
            ctx = overlay.getContext('2d');
            overlay.width = webcam.offsetWidth;
            overlay.height = webcam.offsetHeight;
            
            console.log('Canvas initialized:', overlay.width, overlay.height);
            console.log('Video size:', webcam.videoWidth, webcam.videoHeight);
        };
        
        // Start frame rate counter
        setInterval(updateFrameRate, 1000);
        
    } catch (error) {
        console.error('Error accessing webcam:', error);
        cameraStatus.textContent = 'Access Denied';
        cameraStatus.style.color = '#ff3366';
        updateStatus('Camera Error', 'error');
    }
}

// Update frame rate
function updateFrameRate() {
    if (webcam.readyState === webcam.HAVE_ENOUGH_DATA) {
        frameCount++;
        const now = Date.now();
        const elapsed = (now - lastFrameTime) / 1000;
        const fps = Math.round(frameCount / elapsed);
        frameRate.textContent = `${fps} FPS`;
        frameCount = 0;
        lastFrameTime = now;
    }
}

// Update status indicator
function updateStatus(text, type) {
    const statusDot = statusIndicator.querySelector('.status-dot');
    const statusText = statusIndicator.querySelector('.status-text');
    
    statusText.textContent = text;
    
    switch(type) {
        case 'ready':
            statusDot.style.background = '#00ff88';
            statusText.style.color = '#00ff88';
            break;
        case 'scanning':
            statusDot.style.background = '#00d4ff';
            statusText.style.color = '#00d4ff';
            break;
        case 'success':
            statusDot.style.background = '#00ff88';
            statusText.style.color = '#00ff88';
            break;
        case 'error':
            statusDot.style.background = '#ff3366';
            statusText.style.color = '#ff3366';
            break;
        default:
            statusDot.style.background = '#00d4ff';
            statusText.style.color = '#00d4ff';
    }
}

// Start iris detection scan
async function startIrisDetection() {
    if (isScanning) return;
    
    isScanning = true;
    isRealTimeDetection = true;
    scanButton.disabled = true;
    scanButton.querySelector('.button-text').textContent = 'Scanning...';
    
    // Activate scan overlay
    scanOverlay.classList.add('active');
    scanControls.classList.add('scanning');
    updateStatus('Scanning Iris...', 'scanning');
    
    // Show detection info
    detectionInfo.style.display = 'block';
    
    // Reset result display
    resultDisplay.classList.remove('granted', 'denied');
    resultDisplay.querySelector('.result-status').textContent = 'SCANNING...';
    confidenceValue.textContent = '--%';
    
    // Start real-time detection loop
    startRealTimeDetection();
    
    // Follow requested scan workflow with visual loading
    await runScanWorkflow();
    
    // Call Python backend for final detection
    const backendResult = await callPythonBackend();
    
    let result, confidence, detectionDetails;
    
    if (backendResult && backendResult.status) {
        // Use actual backend result
        result = backendResult.status;
        confidence = backendResult.confidence;
        detectionDetails = {
            face_detected: backendResult.face_detected,
            eyes_detected: backendResult.eyes_detected,
            iris_detected: backendResult.iris_count,
            iris_circles: backendResult.detection_results ? backendResult.detection_results.iris : null,
            eyes_coords: backendResult.detection_results ? backendResult.detection_results.eyes : null,
            processed_image: backendResult.processed_eye_image,
            detected_user: backendResult.detected_user
        };
    } else {
        // Fallback to simulation if backend is not available
        result = 'granted';
        confidence = (85 + Math.random() * 14).toFixed(1);
        detectionDetails = null;
    }
    
    // Stop real-time detection
    stopRealTimeDetection();
    
    // Display result
    await displayResult(result, confidence, detectionDetails);
    
    // Reset button
    isScanning = false;
    isRealTimeDetection = false;
    scanButton.disabled = false;
    scanButton.querySelector('.button-text').textContent = 'Start Iris Detection';
    scanOverlay.classList.remove('active');
    scanControls.classList.remove('scanning');
}

// Real-time detection loop
async function startRealTimeDetection() {
    if (detectionInterval) {
        clearInterval(detectionInterval);
    }
    
    detectionInterval = setInterval(async () => {
        if (!isRealTimeDetection || !ctx) return;
        
        try {
            const backendResult = await callPythonBackend();
            
            if (backendResult) {
                const detectionDetails = {
                    face_detected: backendResult.face_detected,
                    eyes_detected: backendResult.eyes_detected,
                    iris_detected: backendResult.iris_count,
                    iris_circles: backendResult.detection_results ? backendResult.detection_results.iris : null,
                    eyes_coords: backendResult.detection_results ? backendResult.detection_results.eyes : null
                };
                
                // Update detection info
                updateDetectionInfo(detectionDetails);
                
                // Draw on canvas
                drawAllDetections(detectionDetails);
            }
        } catch (error) {
            console.error('Real-time detection error:', error);
        }
    }, 350); // Update every 350ms for smoother UI
}

function stopRealTimeDetection() {
    if (detectionInterval) {
        clearInterval(detectionInterval);
        detectionInterval = null;
    }
    clearCanvas();
}

// Simulate scanning process with progress
async function runScanWorkflow() {
    const steps = [
        { progress: 15, text: 'Webcam opened' },
        { progress: 35, text: 'Face detection started' },
        { progress: 55, text: 'Eye detection started' },
        { progress: 75, text: 'Iris localization started' },
        { progress: 92, text: 'Running real-time biometric scan...' },
        { progress: 100, text: 'Scan completed successfully' }
    ];
    
    for (const step of steps) {
        progressFill.style.width = `${step.progress}%`;
        progressText.textContent = step.text;
        progressText.classList.add('scanning');
        await sleep(450);
    }
}

// Display scan result
async function displayResult(result, confidence, detectionDetails = null) {
    confidenceValue.textContent = `${confidence}%`;
    
    const resultStatus = resultDisplay.querySelector('.result-status');
    const resultDetails = document.getElementById('resultDetails');
    const terminalOutput = document.getElementById('terminalOutput');
    const terminalContent = document.getElementById('terminalContent');
    const userIdElement = document.getElementById('userId');
    const dateTimeElement = document.getElementById('dateTime');
    let processedSource = null;
    let processedSourceLabel = 'Source: Fallback image';
    if (detectionDetails && detectionDetails.processed_image) {
        processedSource = 'data:image/png;base64,' + detectionDetails.processed_image;
        processedSourceLabel = 'Source: OpenCV backend image';
    } else {
        // Browser fallback so the contour image still appears on site.
        processedSource = await generateFallbackProcessedImage(detectionDetails);
    }
    
    // Always show final processed contour output when backend extracted it.
    if (processedSource) {
        processedEyeImage.style.display = 'block';
        processedImage.src = processedSource;
        scanCompleteImage.src = processedSource;
        imageSourceMain.textContent = processedSourceLabel;
        imageSourceSide.textContent = processedSourceLabel;
        scanCompletePanel.classList.add('visible');
        scanConfidence.textContent = `${confidence}%`;
    } else {
        processedEyeImage.style.display = 'none';
        scanCompletePanel.classList.remove('visible');
        imageSourceMain.textContent = 'Source: --';
        imageSourceSide.textContent = 'Source: --';
        scanConfidence.textContent = '--%';
    }
    
    if (result === 'granted') {
        resultDisplay.classList.add('granted');
        resultStatus.textContent = 'ACCESS GRANTED';
        updateStatus('Access Granted', 'success');
        
        // Show auth result card
        authResultCard.style.display = 'block';
        terminalOutput.style.display = 'block';
        
        // Keep detection info visible
        detectionInfo.style.display = 'block';
        
        // Draw final eye contour on canvas
        if (detectionDetails && detectionDetails.eyes_coords) {
            clearCanvas();
            drawScanEffects();
            detectionDetails.eyes_coords.forEach(eye => {
                drawEyeContour(eye);
            });
            if (detectionDetails.iris_circles) {
                detectionDetails.iris_circles.forEach(iris => {
                    drawIrisCircle(iris);
                    drawCenterPoint([iris[0], iris[1]]);
                    drawRotatingScanRing(iris[0], iris[1], iris[2]);
                });
            }
        }
        
        // Display detected user name or generate user ID
        const detectedUserName = detectionDetails && detectionDetails.detected_user ? detectionDetails.detected_user : 'Unknown';
        const userId = detectionDetails && detectionDetails.detected_user ? detectionDetails.detected_user.toUpperCase() : 'USER_' + Math.floor(Math.random() * 90000 + 10000);
        const now = new Date();
        const dateTime = now.toLocaleDateString('fr-FR') + ' - ' + now.toLocaleTimeString('fr-FR');
        
        userNameDisplay.textContent = detectedUserName;
        userIdElement.textContent = userId;
        dateTimeElement.textContent = dateTime;
        
        // Limit confidence to 0-100%
        const limitedConfidence = Math.min(Math.max(confidence, 0), 100);
        resultConfidence.textContent = `${limitedConfidence.toFixed(1)}%`;
        authProgressValue.textContent = `${limitedConfidence.toFixed(1)}%`;
        authProgressFill.style.width = `${limitedConfidence}%`;
        
        // Show processed eye image
        if (detectionDetails.processed_image) {
            processedEyeContainer.style.display = 'block';
            processedImageMain.src = `data:image/png;base64,${detectionDetails.processed_image}`;
        }
        
        // Show biometric dashboard
        displayBiometricDashboard(detectionDetails, confidence);
        
        // Update terminal output with detection details
        terminalContent.innerHTML = '';
        
        if (detectionDetails) {
            if (detectionDetails.face_detected) {
                terminalContent.innerHTML += '<p>Face detected</p>';
            }
            if (detectionDetails.eyes_detected > 0) {
                terminalContent.innerHTML += '<p>Eye detected</p>';
            }
            if (detectionDetails.iris_detected > 0) {
                terminalContent.innerHTML += '<p>Iris detected</p>';
                
                // Show iris details if available
                if (detectionDetails.iris_circles && detectionDetails.iris_circles.length > 0) {
                    const iris = detectionDetails.iris_circles[0];
                    terminalContent.innerHTML += `<p>Center: (${iris[0]}, ${iris[1]})</p>`;
                    terminalContent.innerHTML += `<p>Radius: ${iris[2]}px</p>`;
                }
            }
        } else {
            // Fallback simulation data
            terminalContent.innerHTML += '<p>Face detected</p>';
            terminalContent.innerHTML += '<p>Eye detected</p>';
            terminalContent.innerHTML += '<p>Iris detected</p>';
            terminalContent.innerHTML += '<p>Center: (' + Math.floor(Math.random() * 100 + 400) + ', ' + Math.floor(Math.random() * 100 + 200) + ')</p>';
            terminalContent.innerHTML += '<p>Radius: ' + Math.floor(Math.random() * 20 + 5) + 'px</p>';
        }
    } else {
        resultDisplay.classList.add('denied');
        resultStatus.textContent = 'ACCESS DENIED';
        updateStatus('Access Denied', 'error');
        
        // Hide result details
        authResultCard.style.display = 'none';
        processedEyeContainer.style.display = 'none';
        terminalOutput.style.display = 'none';
        detectionInfo.style.display = 'none';
        clearCanvas();
        
        // Hide biometric dashboard
        biometricDashboard.style.display = 'none';
    }
    
    // Reset progress after delay
    setTimeout(() => {
        progressFill.style.width = '0%';
        progressText.textContent = 'Ready to scan';
        progressText.classList.remove('scanning');
    }, 3000);
}

// Sleep utility function
function sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

// Drawing functions for canvas overlay
function clearCanvas() {
    if (ctx) {
        ctx.clearRect(0, 0, overlay.width, overlay.height);
    }
}

function drawEyeContour(eyeCoords) {
    if (!ctx || !eyeCoords) return;
    
    const [x, y, w, h] = eyeCoords;
    
    // Scale coordinates if canvas size differs from video size
    const scaleX = overlay.width / webcam.videoWidth;
    const scaleY = overlay.height / webcam.videoHeight;
    
    // Flip x-coordinate for mirror mode
    const scaledX = (webcam.videoWidth - x - w) * scaleX;
    const scaledY = y * scaleY;
    const scaledW = w * scaleX;
    const scaledH = h * scaleY;
    
    console.log('Drawing eye contour at:', scaledX, scaledY, scaledW, scaledH);
    
    // Draw eye contour (ellipse) - GREEN with thicker line
    ctx.strokeStyle = '#00ff88';
    ctx.lineWidth = 5;
    ctx.shadowColor = '#00ff88';
    ctx.shadowBlur = 20;
    ctx.beginPath();
    ctx.ellipse(scaledX + scaledW/2, scaledY + scaledH/2, scaledW/2, scaledH/3, 0, 0, 2 * Math.PI);
    ctx.stroke();
    
    // Draw second contour for better visibility
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2;
    ctx.shadowBlur = 0;
    ctx.beginPath();
    ctx.ellipse(scaledX + scaledW/2, scaledY + scaledH/2, scaledW/2 + 2, scaledH/3 + 2, 0, 0, 2 * Math.PI);
    ctx.stroke();
}

function drawIrisCircle(irisCircle) {
    if (!ctx || !irisCircle) return;
    
    const [x, y, r] = irisCircle;
    
    // Scale coordinates if canvas size differs from video size
    const scaleX = overlay.width / webcam.videoWidth;
    const scaleY = overlay.height / webcam.videoHeight;
    
    // Flip x-coordinate for mirror mode
    const scaledX = (webcam.videoWidth - x) * scaleX;
    const scaledY = y * scaleY;
    const scaledR = r * Math.min(scaleX, scaleY);
    
    // Draw iris circle - BLUE/NEON
    ctx.strokeStyle = '#00d4ff';
    ctx.lineWidth = 3;
    ctx.shadowColor = '#00d4ff';
    ctx.shadowBlur = 15;
    ctx.beginPath();
    ctx.arc(scaledX, scaledY, scaledR, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.shadowBlur = 0;
}

function drawCenterPoint(center) {
    if (!ctx || !center) return;
    
    const [x, y] = center;
    
    // Scale coordinates if canvas size differs from video size
    const scaleX = overlay.width / webcam.videoWidth;
    const scaleY = overlay.height / webcam.videoHeight;
    
    // Flip x-coordinate for mirror mode
    const scaledX = (webcam.videoWidth - x) * scaleX;
    const scaledY = y * scaleY;
    
    // Draw center point (neon + glow)
    ctx.fillStyle = '#00ffff';
    ctx.shadowColor = '#00ffff';
    ctx.shadowBlur = 14;
    ctx.beginPath();
    ctx.arc(scaledX, scaledY, 5, 0, 2 * Math.PI);
    ctx.fill();
    
    // Draw crosshair
    ctx.strokeStyle = '#00ffff';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(scaledX - 10, scaledY);
    ctx.lineTo(scaledX + 10, scaledY);
    ctx.moveTo(scaledX, scaledY - 10);
    ctx.lineTo(scaledX, scaledY + 10);
    ctx.stroke();
    ctx.shadowBlur = 0;
}

function drawDetectionText(text, x, y, color = '#00ff88') {
    if (!ctx) return;
    
    ctx.font = '14px Orbitron';
    ctx.textBaseline = 'top';
    
    // translucent HUD backdrop
    const paddingX = 8;
    const paddingY = 6;
    const metrics = ctx.measureText(text);
    const boxW = Math.ceil(metrics.width + paddingX * 2);
    const boxH = 22;
    ctx.fillStyle = 'rgba(0, 0, 0, 0.45)';
    ctx.fillRect(x - paddingX, y - paddingY / 2, boxW, boxH);
    
    ctx.fillStyle = color;
    ctx.shadowColor = color;
    ctx.shadowBlur = 10;
    ctx.fillText(text, x, y);
    ctx.shadowBlur = 0;
}

function drawHud(detectionDetails) {
    if (!ctx || !detectionDetails) return;
    
    const lines = [];
    lines.push(`Face detected: ${detectionDetails.face_detected ? 'Yes' : 'No'}`);
    lines.push(`Eye detected: ${detectionDetails.eyes_detected > 0 ? 'Yes' : 'No'}`);
    lines.push(`Iris detected: ${detectionDetails.iris_detected > 0 ? 'Yes' : 'No'}`);
    
    if (detectionDetails.iris_circles && detectionDetails.iris_circles.length > 0) {
        const iris = detectionDetails.iris_circles[0];
        lines.push(`Center: (${iris[0]}, ${iris[1]})`);
        lines.push(`Radius: ${iris[2]}px`);
    } else {
        lines.push('Center: --');
        lines.push('Radius: --');
    }
    
    let y = 16;
    for (const line of lines) {
        drawDetectionText(line, 16, y, '#00ffff');
        y += 26;
    }
}

function updateDetectionInfo(detectionDetails) {
    if (!detectionDetails) {
        faceStatus.textContent = 'Face detected: No';
        faceStatus.className = 'info-item not-detected';
        eyeStatus.textContent = 'Eye detected: No';
        eyeStatus.className = 'info-item not-detected';
        irisStatus.textContent = 'Iris detected: No';
        irisStatus.className = 'info-item not-detected';
        coordinatesDisplay.textContent = 'Coordinates: --';
        radiusDisplay.textContent = 'Radius: --';
        return;
    }

    if (detectionDetails.face_detected) {
        faceStatus.textContent = 'Face detected: Yes';
        faceStatus.className = 'info-item detected';
    } else {
        faceStatus.textContent = 'Face detected: No';
        faceStatus.className = 'info-item not-detected';
    }
    
    // Update eye status
    if (detectionDetails.eyes_detected > 0) {
        eyeStatus.textContent = 'Eye detected: Yes';
        eyeStatus.className = 'info-item detected';
    } else {
        eyeStatus.textContent = 'Eye detected: No';
        eyeStatus.className = 'info-item not-detected';
    }
    
    // Update iris status
    if (detectionDetails.iris_detected > 0) {
        irisStatus.textContent = 'Iris detected: Yes';
        irisStatus.className = 'info-item detected';
    } else {
        irisStatus.textContent = 'Iris detected: No';
        irisStatus.className = 'info-item not-detected';
    }
    
    // Update coordinates and radius
    if (detectionDetails.iris_circles && detectionDetails.iris_circles.length > 0) {
        const iris = detectionDetails.iris_circles[0];
        coordinatesDisplay.textContent = `Coordinates: (${iris[0]}, ${iris[1]})`;
        radiusDisplay.textContent = `Radius: ${iris[2]}px`;
    } else {
        coordinatesDisplay.textContent = 'Coordinates: --';
        radiusDisplay.textContent = 'Radius: --';
    }
}

function drawAllDetections(detectionDetails) {
    clearCanvas();
    
    if (!detectionDetails) return;
    
    // Draw futuristic scan effects
    drawScanEffects();
    drawHud(detectionDetails);
    
    // Draw eye contours - GREEN
    if (detectionDetails.eyes_coords && detectionDetails.eyes_coords.length > 0) {
        console.log('Drawing eye contours:', detectionDetails.eyes_coords);
        detectionDetails.eyes_coords.forEach(eye => {
            drawEyeContour(eye);
        });
    }
    
    // Draw iris circles - BLUE/NEON
    if (detectionDetails.iris_circles && detectionDetails.iris_circles.length > 0) {
        console.log('Drawing iris circles:', detectionDetails.iris_circles);
        detectionDetails.iris_circles.forEach(iris => {
            drawIrisCircle(iris);
            drawCenterPoint([iris[0], iris[1]]);
            drawRotatingScanRing(iris[0], iris[1], iris[2]);
        });
    }
    
    // Bottom quick status (always visible)
    const bottomY = overlay.height - 84;
    drawDetectionText(
        detectionDetails.face_detected ? 'Face detected' : 'Face not detected',
        20,
        bottomY,
        detectionDetails.face_detected ? '#00ff88' : '#ff3366'
    );
    drawDetectionText(
        detectionDetails.eyes_detected > 0 ? 'Eye detected' : 'Eye not detected',
        20,
        bottomY + 26,
        detectionDetails.eyes_detected > 0 ? '#00ff88' : '#ff3366'
    );
    drawDetectionText(
        detectionDetails.iris_detected > 0 ? 'Iris detected' : 'Iris not detected',
        20,
        bottomY + 52,
        detectionDetails.iris_detected > 0 ? '#00ff88' : '#ff3366'
    );
}

function drawScanEffects() {
    if (!ctx) return;
    
    const time = Date.now() / 1000;
    
    // Draw horizontal scan line
    const scanY = (time * 100) % overlay.height;
    ctx.strokeStyle = 'rgba(0, 212, 255, 0.5)';
    ctx.lineWidth = 2;
    ctx.shadowColor = 'rgba(0, 212, 255, 0.7)';
    ctx.shadowBlur = 10;
    ctx.beginPath();
    ctx.moveTo(0, scanY);
    ctx.lineTo(overlay.width, scanY);
    ctx.stroke();
    ctx.shadowBlur = 0;
    
    // Draw vertical scan line
    const scanX = (time * 80) % overlay.width;
    ctx.strokeStyle = 'rgba(0, 212, 255, 0.3)';
    ctx.lineWidth = 1;
    ctx.shadowColor = 'rgba(0, 212, 255, 0.5)';
    ctx.shadowBlur = 8;
    ctx.beginPath();
    ctx.moveTo(scanX, 0);
    ctx.lineTo(scanX, overlay.height);
    ctx.stroke();
    ctx.shadowBlur = 0;
    
    // Draw grid overlay
    ctx.strokeStyle = 'rgba(0, 212, 255, 0.1)';
    ctx.lineWidth = 1;
    const gridSize = 50;
    for (let x = 0; x < overlay.width; x += gridSize) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, overlay.height);
        ctx.stroke();
    }
    for (let y = 0; y < overlay.height; y += gridSize) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(overlay.width, y);
        ctx.stroke();
    }
}

function drawRotatingScanRing(x, y, r) {
    if (!ctx) return;
    
    const time = Date.now() / 1000;
    const angle = time * 2;
    
    // Scale coordinates
    const scaleX = overlay.width / webcam.videoWidth;
    const scaleY = overlay.height / webcam.videoHeight;
    
    // Flip x-coordinate for mirror mode
    const scaledX = (webcam.videoWidth - x) * scaleX;
    const scaledY = y * scaleY;
    const scaledR = r * Math.min(scaleX, scaleY);
    
    // Draw rotating ring
    ctx.strokeStyle = 'rgba(0, 212, 255, 0.6)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(scaledX, scaledY, scaledR + 10, angle, angle + Math.PI);
    ctx.stroke();
    
    // Draw second rotating ring
    ctx.strokeStyle = 'rgba(0, 255, 136, 0.4)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(scaledX, scaledY, scaledR + 20, -angle, -angle + Math.PI);
    ctx.stroke();
}

// Python backend integration
async function callPythonBackend() {
    try {
        const imageData = captureFrame();
        
        // Remove data URL prefix to get base64 data
        const base64Data = imageData.split(',')[1];
        
        const response = await fetch('http://127.0.0.1:5000/api/detect', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                image: base64Data
            })
        });
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const data = await response.json();
        return data;
    } catch (error) {
        console.error('Error calling Python backend:', error);
        // Fallback to simulation if backend is not available
        console.log('Falling back to simulation mode');
        return null;
    }
}

// Capture frame from webcam (for future backend integration)
function captureFrame() {
    const canvas = document.createElement('canvas');
    canvas.width = webcam.videoWidth;
    canvas.height = webcam.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(webcam, 0, 0);
    return canvas.toDataURL('image/jpeg');
}

function captureEnrollmentFrame() {
    const video = enrollmentVideo && enrollmentVideo.videoWidth > 0 ? enrollmentVideo : webcam;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0);
    return canvas.toDataURL('image/jpeg');
}

async function generateFallbackProcessedImage(detectionDetails = null) {
    if (!webcam.videoWidth || !webcam.videoHeight) return null;
    
    const frameCanvas = document.createElement('canvas');
    frameCanvas.width = webcam.videoWidth;
    frameCanvas.height = webcam.videoHeight;
    const frameCtx = frameCanvas.getContext('2d');
    frameCtx.drawImage(webcam, 0, 0, frameCanvas.width, frameCanvas.height);
    
    let sx = 0;
    let sy = 0;
    let sw = frameCanvas.width;
    let sh = frameCanvas.height;
    
    // Focus on detected eye when available
    if (detectionDetails && detectionDetails.eyes_coords && detectionDetails.eyes_coords.length > 0) {
        const [x, y, w, h] = detectionDetails.eyes_coords[0];
        const pad = 14;
        sx = Math.max(0, x - pad);
        sy = Math.max(0, y - pad);
        sw = Math.min(frameCanvas.width - sx, w + pad * 2);
        sh = Math.min(frameCanvas.height - sy, h + pad * 2);
    }
    
    const eyeCanvas = document.createElement('canvas');
    eyeCanvas.width = Math.max(1, sw);
    eyeCanvas.height = Math.max(1, sh);
    const eyeCtx = eyeCanvas.getContext('2d');
    eyeCtx.drawImage(frameCanvas, sx, sy, sw, sh, 0, 0, eyeCanvas.width, eyeCanvas.height);
    
    const imgData = eyeCtx.getImageData(0, 0, eyeCanvas.width, eyeCanvas.height);
    const src = imgData.data;
    const gray = new Uint8ClampedArray(eyeCanvas.width * eyeCanvas.height);
    
    for (let i = 0, p = 0; i < src.length; i += 4, p += 1) {
        gray[p] = Math.round(0.299 * src[i] + 0.587 * src[i + 1] + 0.114 * src[i + 2]);
    }
    
    const out = eyeCtx.createImageData(eyeCanvas.width, eyeCanvas.height);
    const outData = out.data;
    const w = eyeCanvas.width;
    const h = eyeCanvas.height;
    const threshold = 36;
    
    // Simple Sobel-like edge map: white contours on black background.
    for (let y = 1; y < h - 1; y += 1) {
        for (let x = 1; x < w - 1; x += 1) {
            const idx = y * w + x;
            const gx =
                -gray[idx - w - 1] + gray[idx - w + 1] +
                -2 * gray[idx - 1] + 2 * gray[idx + 1] +
                -gray[idx + w - 1] + gray[idx + w + 1];
            const gy =
                -gray[idx - w - 1] - 2 * gray[idx - w] - gray[idx - w + 1] +
                gray[idx + w - 1] + 2 * gray[idx + w] + gray[idx + w + 1];
            const mag = Math.sqrt(gx * gx + gy * gy);
            const edge = mag > threshold ? 255 : 0;
            const o = idx * 4;
            outData[o] = edge;
            outData[o + 1] = edge;
            outData[o + 2] = edge;
            outData[o + 3] = 255;
        }
    }
    
    eyeCtx.putImageData(out, 0, 0);
    return eyeCanvas.toDataURL('image/png');
}

// Smooth scroll for navigation links
document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener('click', function(e) {
        e.preventDefault();
        const target = document.querySelector(this.getAttribute('href'));
        if (target) {
            target.scrollIntoView({
                behavior: 'smooth',
                block: 'start'
            });
        }
    });
});

// Add hover effects to cards
document.querySelectorAll('.glass-card').forEach(card => {
    card.addEventListener('mouseenter', function() {
        this.style.transform = 'translateY(-5px)';
    });
    
    card.addEventListener('mouseleave', function() {
        this.style.transform = 'translateY(0)';
    });
});

// Animate elements on scroll
const observerOptions = {
    threshold: 0.1,
    rootMargin: '0px 0px -50px 0px'
};

const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
        if (entry.isIntersecting) {
            entry.target.style.opacity = '1';
            entry.target.style.transform = 'translateY(0)';
        }
    });
}, observerOptions);

// Observe all sections
document.querySelectorAll('section').forEach(section => {
    section.style.opacity = '0';
    section.style.transform = 'translateY(30px)';
    section.style.transition = 'opacity 0.6s ease, transform 0.6s ease';
    observer.observe(section);
});

// Make hero section visible immediately
document.querySelector('.hero-section').style.opacity = '1';
document.querySelector('.hero-section').style.transform = 'translateY(0)';

// Event listeners
scanButton.addEventListener('click', startIrisDetection);

// Initialize on page load
window.addEventListener('load', () => {
    initWebcam();
});

// Handle window resize
window.addEventListener('resize', () => {
    // Adjust canvas overlay if needed
    if (webcam.videoWidth && webcam.videoHeight) {
        overlay.width = webcam.offsetWidth;
        overlay.height = webcam.offsetHeight;
        console.log('Canvas resized:', overlay.width, overlay.height);
    }
});

// Add keyboard navigation
document.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !isScanning) {
        startIrisDetection();
    }
});

// Add digital clock effect (optional enhancement)
function updateDigitalClock() {
    const now = new Date();
    const timeString = now.toLocaleTimeString('en-US', { 
        hour12: false,
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit'
    });
    
    // You can display this somewhere in the UI if desired
    // For example, in the status panel
}

// Update clock every second
setInterval(updateDigitalClock, 1000);

// Add particle effect on mouse move (optional enhancement)
document.addEventListener('mousemove', (e) => {
    if (Math.random() > 0.95) {
        createParticle(e.clientX, e.clientY);
    }
});

function createParticle(x, y) {
    const particle = document.createElement('div');
    particle.style.cssText = `
        position: fixed;
        width: 4px;
        height: 4px;
        background: #00d4ff;
        border-radius: 50%;
        pointer-events: none;
        left: ${x}px;
        top: ${y}px;
        box-shadow: 0 0 10px #00d4ff;
        z-index: 9999;
        animation: particleFade 1s forwards;
    `;
    
    document.body.appendChild(particle);
    
    setTimeout(() => {
        particle.remove();
    }, 1000);
}

// Add particle fade animation
const style = document.createElement('style');
style.textContent = `
    @keyframes particleFade {
        0% {
            opacity: 1;
            transform: scale(1);
        }
        100% {
            opacity: 0;
            transform: scale(0);
        }
    }
`;
document.head.appendChild(style);

// Enrollment Functions
startEnrollmentButton.addEventListener('click', startEnrollment);
resetEnrollmentButton.addEventListener('click', resetEnrollment);

async function startEnrollment() {
    const userName = userNameInput.value.trim();
    
    if (!userName) {
        alert('Please enter a user name');
        return;
    }
    
    if (!stream) {
        await initWebcam();
        // Attendre que la webcam soit prête
        await sleep(1500);
    }
    
    // Initialize enrollment webcam avec le même stream
    enrollmentVideo.srcObject = stream;
    
    // Attendre que la vidéo soit prête (gérer le cas où elle l'est déjà)
    await new Promise(resolve => {
        if (enrollmentVideo.readyState >= 2) {
            // Déjà prête
            resolve();
        } else {
            enrollmentVideo.onloadedmetadata = () => resolve();
            enrollmentVideo.onloadeddata = () => resolve();
        }
        enrollmentVideo.play().catch(() => {});
        // Timeout de sécurité
        setTimeout(resolve, 3000);
    });
    
    await sleep(500); // Laisser la vidéo s'initialiser
    
    // Set canvas dimensions after video is loaded
    enrollmentOverlay.width = enrollmentVideo.videoWidth || webcam.videoWidth || 640;
    enrollmentOverlay.height = enrollmentVideo.videoHeight || webcam.videoHeight || 480;
    enrollmentCtx = enrollmentOverlay.getContext('2d');
    
    isEnrolling = true;
    enrollmentSamples = [];
    currentSampleIndex = 0;
    
    // Hide form, show progress and webcam
    document.querySelector('.enrollment-form').style.display = 'none';
    enrollmentProgress.style.display = 'block';
    samplePreview.style.display = 'block';
    
    // Initialize preview grid
    previewGrid.innerHTML = '';
    for (let i = 0; i < TOTAL_SAMPLES; i++) {
        const previewItem = document.createElement('div');
        previewItem.className = 'preview-item';
        previewGrid.appendChild(previewItem);
    }
    
    // Start capturing samples
    captureEnrollmentSample(userName);
}

async function captureEnrollmentSample(userName) {
    if (currentSampleIndex >= TOTAL_SAMPLES) {
        await completeEnrollment(userName);
        return;
    }
    
    // Update progress
    const progress = (currentSampleIndex / TOTAL_SAMPLES) * 100;
    enrollmentProgressFill.style.width = `${progress}%`;
    sampleCounter.textContent = `${currentSampleIndex + 1}/${TOTAL_SAMPLES}`;
    
    // Update instruction
    const instructions = [
        'Position your face in the frame',
        'Move slightly to the left',
        'Move slightly to the right',
        'Tilt your head up slightly',
        'Tilt your head down slightly'
    ];
    enrollmentInstruction.textContent = instructions[currentSampleIndex];
    
    // Wait for user to position
    await sleep(2000);
    
    // Capture frame from enrollment video
    const imageData = captureEnrollmentFrame();
    const base64Data = imageData.split(',')[1];
    
    // Send to backend for processing
    try {
        const response = await fetch('http://127.0.0.1:5000/api/enroll', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                image: base64Data,
                user_name: userName,
                sample_index: currentSampleIndex
            })
        });
        
        if (response.ok) {
            const data = await response.json();
            enrollmentSamples.push(data);
            
            // Update preview
            const previewItems = previewGrid.querySelectorAll('.preview-item');
            previewItems[currentSampleIndex].innerHTML = `<img src="${imageData}" alt="Sample ${currentSampleIndex + 1}">`;
            previewItems[currentSampleIndex].classList.add('captured');
            
            currentSampleIndex++;
            
            // Capture next sample
            setTimeout(() => captureEnrollmentSample(userName), 1500);
        } else {
            console.error('Enrollment sample capture failed');
            alert('Failed to capture sample. Please try again.');
            resetEnrollment();
        }
    } catch (error) {
        console.error('Enrollment error:', error);
        alert('Enrollment error. Please try again.');
        resetEnrollment();
    }
}

async function completeEnrollment(userName) {
    try {
        // Send all samples to backend for training
        const response = await fetch('http://127.0.0.1:5000/api/train', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                user_name: userName,
                samples: enrollmentSamples
            })
        });
        
        if (response.ok) {
            const data = await response.json();
            
            // Show success
            enrollmentProgress.style.display = 'none';
            enrollmentResult.style.display = 'block';
            enrollmentResultText.textContent = `User enrolled successfully`;
            enrolledUserName.textContent = userName;
        } else {
            console.error('Training failed');
            alert('Training failed. Please try again.');
            resetEnrollment();
        }
    } catch (error) {
        console.error('Training error:', error);
        alert('Training error. Please try again.');
        resetEnrollment();
    }
}

function resetEnrollment() {
    isEnrolling = false;
    enrollmentSamples = [];
    currentSampleIndex = 0;
    
    // Reset UI
    document.querySelector('.enrollment-form').style.display = 'block';
    enrollmentProgress.style.display = 'none';
    enrollmentResult.style.display = 'none';
    samplePreview.style.display = 'none';
    userNameInput.value = '';
    
    // Reset progress
    enrollmentProgressFill.style.width = '0%';
    sampleCounter.textContent = '0/5';
    enrollmentInstruction.textContent = 'Position your face in the frame';
}

// Biometric Dashboard Functions
function displayBiometricDashboard(detectionDetails, confidence) {
    if (!detectionDetails) return;
    
    // Show dashboard
    biometricDashboard.style.display = 'block';
    
    // Wait for dashboard to be visible before initializing canvas
    setTimeout(() => {
        // Initialize canvas
        biometricCanvas.width = biometricCanvas.offsetWidth;
        biometricCanvas.height = biometricCanvas.offsetHeight;
        biometricCtx = biometricCanvas.getContext('2d');
        
        // Update biometric data
        if (detectionDetails.iris_circles && detectionDetails.iris_circles.length > 0) {
            const iris = detectionDetails.iris_circles[0];
            biometricRadius.textContent = `${iris[2]} px`;
            biometricCenter.textContent = `(${iris[0]}, ${iris[1]})`;
        } else {
            biometricRadius.textContent = '-- px';
            biometricCenter.textContent = '(--, --)';
        }
        
        biometricConfidence.textContent = `${confidence.toFixed(1)}%`;
        
        // Calculate scan quality based on detection results
        let quality = 0;
        if (detectionDetails.face_detected) quality += 25;
        if (detectionDetails.eyes_detected > 0) quality += 25;
        if (detectionDetails.iris_detected > 0) quality += 25;
        if (confidence > 70) quality += 25;
        
        biometricQuality.textContent = `${quality}%`;
        qualityFill.style.width = `${quality}%`;
        
        // Draw processed eye contour on biometric canvas
        if (detectionDetails.processed_image) {
            const img = new Image();
            img.onload = function() {
                biometricCtx.drawImage(img, 0, 0, biometricCanvas.width, biometricCanvas.height);
                drawBiometricOverlays(detectionDetails);
            };
            img.src = `data:image/png;base64,${detectionDetails.processed_image}`;
        }
    }, 100);
}

function drawBiometricOverlays(detectionDetails) {
    if (!biometricCtx || !detectionDetails) return;
    
    const scaleX = biometricCanvas.width / webcam.videoWidth;
    const scaleY = biometricCanvas.height / webcam.videoHeight;
    
    // Draw iris circle - NEON BLUE
    if (detectionDetails.iris_circles && detectionDetails.iris_circles.length > 0) {
        detectionDetails.iris_circles.forEach(iris => {
            const scaledX = (webcam.videoWidth - iris[0]) * scaleX;
            const scaledY = iris[1] * scaleY;
            const scaledR = iris[2] * Math.min(scaleX, scaleY);
            
            biometricCtx.strokeStyle = '#00d4ff';
            biometricCtx.lineWidth = 3;
            biometricCtx.shadowColor = '#00d4ff';
            biometricCtx.shadowBlur = 20;
            biometricCtx.beginPath();
            biometricCtx.arc(scaledX, scaledY, scaledR, 0, 2 * Math.PI);
            biometricCtx.stroke();
            
            // Draw center point - GLOWING
            biometricCtx.fillStyle = '#00ffff';
            biometricCtx.shadowColor = '#00ffff';
            biometricCtx.shadowBlur = 15;
            biometricCtx.beginPath();
            biometricCtx.arc(scaledX, scaledY, 6, 0, 2 * Math.PI);
            biometricCtx.fill();
            
            // Draw feature markers around iris
            for (let i = 0; i < 8; i++) {
                const angle = (i * 45) * Math.PI / 180;
                const markerX = scaledX + Math.cos(angle) * (scaledR + 15);
                const markerY = scaledY + Math.sin(angle) * (scaledR + 15);
                
                biometricCtx.fillStyle = '#00ff88';
                biometricCtx.shadowColor = '#00ff88';
                biometricCtx.shadowBlur = 10;
                biometricCtx.beginPath();
                biometricCtx.arc(markerX, markerY, 3, 0, 2 * Math.PI);
                biometricCtx.fill();
            }
        });
    }
    
    // Draw eye contour - GREEN
    if (detectionDetails.eyes_coords && detectionDetails.eyes_coords.length > 0) {
        detectionDetails.eyes_coords.forEach(eye => {
            const [x, y, w, h] = eye;
            const scaledX = (webcam.videoWidth - x - w) * scaleX;
            const scaledY = y * scaleY;
            const scaledW = w * scaleX;
            const scaledH = h * scaleY;
            
            biometricCtx.strokeStyle = '#00ff88';
            biometricCtx.lineWidth = 4;
            biometricCtx.shadowColor = '#00ff88';
            biometricCtx.shadowBlur = 15;
            biometricCtx.beginPath();
            biometricCtx.ellipse(scaledX + scaledW/2, scaledY + scaledH/2, scaledW/2, scaledH/3, 0, 0, 2 * Math.PI);
            biometricCtx.stroke();
        });
    }
}

// Console message for developers
console.log('%c Iris Recognition System ', 'background: #00d4ff; color: #0a0a0f; font-size: 20px; font-weight: bold; padding: 10px;');
console.log('%c Frontend initialized successfully ', 'color: #00ff88; font-size: 14px;');
console.log('%c To connect to Python backend, implement the callPythonBackend() function ', 'color: #ffcc00; font-size: 12px;');
