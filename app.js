const MODEL_URL = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api/model/';
const SCAN_DURATION_MS = 6000; // 6 seconds analysis before locking result

// DOM Elements
const statusDot = document.getElementById('statusDot');
const statusText = document.getElementById('statusText');
const btnModeWebcam = document.getElementById('btnModeWebcam');
const btnModeUpload = document.getElementById('btnModeUpload');
const stageTitle = document.getElementById('stageTitle');
const stageSubtitle = document.getElementById('stageSubtitle');
const scanBeam = document.getElementById('scanBeam');
const scanPercent = document.getElementById('scanPercent');
const scanLabel = document.getElementById('scanLabel');

const webcamLayer = document.getElementById('webcamLayer');
const headGuide = document.getElementById('headGuide');
const webcamVideo = document.getElementById('webcamVideo');
const webcamCanvas = document.getElementById('webcamCanvas');
const webcamActions = document.getElementById('webcamActions');
const btnToggleCam = document.getElementById('btnToggleCam');

const uploadLayer = document.getElementById('uploadLayer');
const fileInput = document.getElementById('fileInput');
const uploadPrompt = document.getElementById('uploadPrompt');
const uploadCanvas = document.getElementById('uploadCanvas');
const uploadActions = document.getElementById('uploadActions');
const btnPickFile = document.getElementById('btnPickFile');
const btnResetUpload = document.getElementById('btnResetUpload');

const profileEmpty = document.getElementById('profileEmpty');
const profileError = document.getElementById('profileError');
const errorHeading = document.getElementById('errorHeading');
const errorMessage = document.getElementById('errorMessage');
const profileResults = document.getElementById('profileResults');
const avatarCanvas = document.getElementById('avatarCanvas');
const confScore = document.getElementById('confScore');
const confBar = document.getElementById('confBar');
const ageValue = document.getElementById('ageValue');
const genderValue = document.getElementById('genderValue');
const faceCountTag = document.getElementById('faceCountTag');
const malePct = document.getElementById('malePct');
const femalePct = document.getElementById('femalePct');
const maleBar = document.getElementById('maleBar');
const femaleBar = document.getElementById('femaleBar');

// Modal Elements
const reportModal = document.getElementById('reportModal');
const modalAvatarCanvas = document.getElementById('modalAvatarCanvas');
const modalMeta = document.getElementById('modalMeta');
const modalAge = document.getElementById('modalAge');
const modalGender = document.getElementById('modalGender');
const modalConfText = document.getElementById('modalConfText');
const modalConfScore = document.getElementById('modalConfScore');
const modalConfBar = document.getElementById('modalConfBar');
const modalMalePct = document.getElementById('modalMalePct');
const modalFemalePct = document.getElementById('modalFemalePct');
const modalMaleBar = document.getElementById('modalMaleBar');
const modalFemaleBar = document.getElementById('modalFemaleBar');
const btnModalContinue = document.getElementById('btnModalContinue');
const btnModalChangeInput = document.getElementById('btnModalChangeInput');

let modelsReady = false;
let webcamStream = null;
let rafId = null;
let isDetecting = false;

// Sampling State for 6-Second Lock
let activeScanMs = 0;
let lastFrameTime = null;
let collectedSamples = [];
let bestConfidenceSeen = -1;

// Offscreen canvas to preserve the clearest face snapshot before turning off camera
const snapshotCanvas = document.createElement('canvas');
snapshotCanvas.width = 180;
snapshotCanvas.height = 180;

// 1. Load AI Models
async function initModels() {
  try {
    await Promise.all([
      faceapi.nets.ssdMobilenetv1.loadFromUri(MODEL_URL),
      faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL),
      faceapi.nets.ageGenderNet.loadFromUri(MODEL_URL)
    ]);
    modelsReady = true;
    statusDot.classList.add('ready');
    statusText.textContent = 'AI System Ready';
    btnToggleCam.disabled = false;
    btnPickFile.disabled = false;
  } catch (err) {
    console.error(err);
    statusDot.classList.add('error');
    statusText.textContent = 'Model Load Failed';
  }
}

window.addEventListener('DOMContentLoaded', () => {
  const wait = setInterval(() => {
    if (typeof faceapi !== 'undefined') {
      clearInterval(wait);
      initModels();
    }
  }, 100);
});

// Helper: Pick ONLY the single biggest (closest) face by area
function getClosestFace(detections) {
  return [...detections].sort((a, b) => {
    const areaA = a.detection.box.width * a.detection.box.height;
    const areaB = b.detection.box.width * b.detection.box.height;
    return areaB - areaA;
  })[0];
}

// Helper: Capture cropped face into a canvas
function drawFaceCrop(targetCanvas, sourceElement, box, isMirrored = false) {
  const pad = Math.max(box.width, box.height) * 0.42;
  const sx = Math.max(0, box.x - pad);
  const sy = Math.max(0, box.y - pad * 1.15);
  const sw = box.width + pad * 2;
  const sh = box.height + pad * 2;

  const ctx = targetCanvas.getContext('2d');
  ctx.clearRect(0, 0, targetCanvas.width, targetCanvas.height);
  ctx.save();
  if (isMirrored) {
    ctx.translate(targetCanvas.width, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(sourceElement, sx, sy, sw, sh, 0, 0, targetCanvas.width, targetCanvas.height);
  ctx.restore();
}

// 2. Profile State Switcher
function setProfileState(state, errTitle = '', errDesc = '') {
  profileEmpty.classList.add('hidden');
  profileError.classList.add('hidden');
  profileResults.classList.add('hidden');

  if (state === 'empty') profileEmpty.classList.remove('hidden');
  if (state === 'error') {
    errorHeading.textContent = errTitle;
    errorMessage.textContent = errDesc;
    profileError.classList.remove('hidden');
  }
  if (state === 'results') profileResults.classList.remove('hidden');
}

// 3. Sleek Biometric Mesh, Micro-Nodes & Eye-Tracking
const MESH_TRIANGLES = [
  [0, 17, 36], [17, 19, 36], [19, 21, 39], [19, 36, 39], [21, 27, 39],
  [21, 22, 27], [22, 24, 42], [22, 27, 42], [24, 26, 45], [24, 42, 45],
  [26, 16, 45], [0, 36, 2], [2, 36, 31], [36, 39, 31], [39, 27, 30],
  [39, 30, 31], [27, 42, 30], [42, 35, 30], [42, 45, 35], [45, 14, 35],
  [16, 45, 14], [2, 31, 48], [31, 30, 51], [31, 48, 51], [30, 35, 51],
  [35, 54, 51], [35, 14, 54], [2, 48, 5], [5, 48, 57], [48, 51, 57],
  [51, 54, 57], [54, 11, 57], [14, 54, 11], [5, 57, 8], [8, 57, 11]
];

function drawEyeReticle(ctx, eyePoints, mirrorX = false, canvasW = 0) {
  let cx = 0, cy = 0;
  const pts = eyePoints.map(p => ({
    x: mirrorX ? canvasW - p.x : p.x,
    y: p.y
  }));
  pts.forEach(p => { cx += p.x; cy += p.y; });
  cx /= pts.length;
  cy /= pts.length;

  const eyeWidth = Math.hypot(pts[3].x - pts[0].x, pts[3].y - pts[0].y);
  const r = Math.max(9, eyeWidth * 0.52);

  ctx.save();
  ctx.strokeStyle = 'rgba(0, 229, 160, 0.85)';
  ctx.lineWidth = 1.25;
  ctx.lineCap = 'round';
  ctx.shadowColor = 'rgba(0, 229, 160, 0.6)';
  ctx.shadowBlur = 6;

  const gap = 0.35;
  for (let i = 0; i < 4; i++) {
    const start = i * (Math.PI / 2) + gap;
    const end = (i + 1) * (Math.PI / 2) - gap;
    ctx.beginPath();
    ctx.arc(cx, cy, r, start, end);
    ctx.stroke();
  }

  ctx.fillStyle = '#FFFFFF';
  ctx.shadowBlur = 4;
  ctx.beginPath();
  ctx.arc(cx, cy, 1.7, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function drawBiometricOverlay(ctx, detection, transformFn = (p) => p, mirrorX = false, canvasW = 0) {
  const rawPts = detection.landmarks.positions;
  const pts = rawPts.map(p => {
    const tp = transformFn(p);
    return { x: mirrorX ? canvasW - tp.x : tp.x, y: tp.y };
  });

  // 1. Hairline Wireframe Mesh
  ctx.save();
  ctx.strokeStyle = 'rgba(0, 229, 160, 0.28)';
  ctx.lineWidth = 0.8;
  ctx.beginPath();
  MESH_TRIANGLES.forEach(([a, b, c]) => {
    ctx.moveTo(pts[a].x, pts[a].y);
    ctx.lineTo(pts[b].x, pts[b].y);
    ctx.lineTo(pts[c].x, pts[c].y);
    ctx.closePath();
  });
  ctx.stroke();

  // 2. Crisp Glowing Micro-Nodes
  const keyDotIndices = [0, 2, 5, 8, 11, 14, 16, 17, 19, 21, 22, 24, 26, 27, 30, 31, 35, 36, 39, 42, 45, 48, 51, 54, 57];
  ctx.shadowColor = 'rgba(0, 229, 160, 0.85)';
  ctx.shadowBlur = 5;
  ctx.fillStyle = 'rgba(240, 255, 250, 0.92)';

  keyDotIndices.forEach(i => {
    const p = pts[i];
    ctx.beginPath();
    ctx.arc(p.x, p.y, 1.5, 0, Math.PI * 2);
    ctx.fill();
  });
  ctx.restore();

  // 3. Active Eye-Tracking Reticles
  const leftEye = detection.landmarks.getLeftEye().map(transformFn);
  const rightEye = detection.landmarks.getRightEye().map(transformFn);
  drawEyeReticle(ctx, leftEye, mirrorX, canvasW);
  drawEyeReticle(ctx, rightEye, mirrorX, canvasW);

  // 4. Floating Age/Gender Pill
  const age = Math.round(detection.age);
  const gender = detection.gender === 'male' ? 'Male' : 'Female';
  const conf = (detection.genderProbability * 100).toFixed(0);
  const label = `${age} yrs  •  ${gender} (${conf}%)`;

  const topY = Math.min(pts[19].y, pts[24].y) - 34;
  const centerX = pts[27].x;
  ctx.save();
  ctx.font = '600 12.5px "Plus Jakarta Sans", sans-serif';
  const tw = ctx.measureText(label).width;
  const pillW = tw + 22;
  const pillH = 26;
  const px = Math.max(12, Math.min(centerX - pillW / 2, canvasW - pillW - 12));
  const py = Math.max(12, topY);

  ctx.fillStyle = 'rgba(17, 24, 39, 0.82)';
  ctx.strokeStyle = 'rgba(0, 212, 180, 0.75)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(px, py, pillW, pillH, 999);
  else ctx.rect(px, py, pillW, pillH);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#FFFFFF';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, px + pillW / 2, py + pillH / 2 + 0.5);
  ctx.restore();
}

// 4. Update Right Profile Panel
function updateProfilePanel(primary, sourceElement, isMirrored = false) {
  const age = Math.round(primary.age);
  const isMale = primary.gender === 'male';
  const genderLabel = isMale ? 'Male' : 'Female';
  const conf = primary.genderProbability * 100;
  const mProb = isMale ? conf : 100 - conf;
  const fProb = isMale ? 100 - conf : conf;

  ageValue.textContent = age;
  genderValue.textContent = genderLabel;
  confScore.textContent = `${conf.toFixed(0)}%`;
  confBar.style.width = `${conf.toFixed(1)}%`;
  faceCountTag.textContent = 'Closest Face Locked';

  malePct.textContent = `${mProb.toFixed(1)}%`;
  femalePct.textContent = `${fProb.toFixed(1)}%`;
  maleBar.style.width = `${mProb.toFixed(1)}%`;
  femaleBar.style.width = `${fProb.toFixed(1)}%`;

  drawFaceCrop(avatarCanvas, sourceElement, primary.detection.box, isMirrored);
  setProfileState('results');
}

// 5. Compute Mode & Most Certain Result, Then Pop Up Report + Turn Off Camera
function computeFinalPrediction(samples) {
  // Age: Mode (most frequently predicted rounded age; tie-break by highest confidence)
  const ageStats = new Map();
  let maleWeight = 0;
  let femaleWeight = 0;
  let maxMaleConf = 0;
  let maxFemaleConf = 0;

  samples.forEach(s => {
    const roundedAge = Math.round(s.age);
    const current = ageStats.get(roundedAge) || { count: 0, confSum: 0 };
    current.count += 1;
    current.confSum += s.genderProbability;
    ageStats.set(roundedAge, current);

    if (s.gender === 'male') {
      maleWeight += s.genderProbability;
      maxMaleConf = Math.max(maxMaleConf, s.genderProbability);
    } else {
      femaleWeight += s.genderProbability;
      maxFemaleConf = Math.max(maxFemaleConf, s.genderProbability);
    }
  });

  // Pick winning age by highest frequency, then highest confidence sum
  let finalAge = Math.round(samples[0].age);
  let bestCount = -1;
  let bestConfSum = -1;
  for (const [age, stat] of ageStats.entries()) {
    if (stat.count > bestCount || (stat.count === bestCount && stat.confSum > bestConfSum)) {
      bestCount = stat.count;
      bestConfSum = stat.confSum;
      finalAge = age;
    }
  }

  // Pick winning gender & most certain confidence
  const isMale = maleWeight >= femaleWeight;
  const finalGender = isMale ? 'Male' : 'Female';
  const winningConf = (isMale ? maxMaleConf : maxFemaleConf) * 100;
  const finalMalePct = isMale ? winningConf : 100 - winningConf;
  const finalFemalePct = isMale ? 100 - winningConf : winningConf;

  return {
    age: finalAge,
    gender: finalGender,
    confidence: winningConf,
    malePct: finalMalePct,
    femalePct: finalFemalePct,
    sampleCount: samples.length
  };
}

function finalizeWebcamScan() {
  const finalData = computeFinalPrediction(collectedSamples);

  // Turn off camera immediately while preserving right panel results
  stopWebcam(true);

  // Sync right panel to the finalized locked values
  ageValue.textContent = finalData.age;
  genderValue.textContent = finalData.gender;
  confScore.textContent = `${finalData.confidence.toFixed(0)}%`;
  confBar.style.width = `${finalData.confidence.toFixed(1)}%`;
  malePct.textContent = `${finalData.malePct.toFixed(1)}%`;
  femalePct.textContent = `${finalData.femalePct.toFixed(1)}%`;
  maleBar.style.width = `${finalData.malePct.toFixed(1)}%`;
  femaleBar.style.width = `${finalData.femalePct.toFixed(1)}%`;

  scanPercent.textContent = '100%';
  scanLabel.textContent = 'Scan complete — Report ready';

  // Populate Pop-Up Report Modal
  const mctx = modalAvatarCanvas.getContext('2d');
  mctx.clearRect(0, 0, modalAvatarCanvas.width, modalAvatarCanvas.height);
  mctx.drawImage(snapshotCanvas, 0, 0, modalAvatarCanvas.width, modalAvatarCanvas.height);

  modalAge.textContent = `${finalData.age} yrs`;
  modalGender.textContent = finalData.gender;
  modalConfText.textContent = `${finalData.confidence.toFixed(1)}% confidence`;
  modalConfScore.textContent = `${finalData.confidence.toFixed(0)}%`;
  modalConfBar.style.width = `${finalData.confidence.toFixed(1)}%`;
  modalMalePct.textContent = `${finalData.malePct.toFixed(1)}%`;
  modalFemalePct.textContent = `${finalData.femalePct.toFixed(1)}%`;
  modalMaleBar.style.width = `${finalData.malePct.toFixed(1)}%`;
  modalFemaleBar.style.width = `${finalData.femalePct.toFixed(1)}%`;
  modalMeta.textContent = `Locked from ${finalData.sampleCount} frames over ${(SCAN_DURATION_MS / 1000).toFixed(0)}s`;

  reportModal.classList.remove('hidden');
}

// 6. LIVE WEBCAM MODE
async function startWebcam() {
  try {
    activeScanMs = 0;
    lastFrameTime = null;
    collectedSamples = [];
    bestConfidenceSeen = -1;
    isDetecting = false;

    webcamStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false
    });
    webcamVideo.srcObject = webcamStream;
    webcamVideo.classList.remove('hidden');
    headGuide.classList.add('hidden');
    scanBeam.classList.add('scanning');
    btnToggleCam.textContent = 'Stop Scanning';
    scanPercent.textContent = '0%';
    scanLabel.textContent = 'Searching for face...';

    webcamVideo.onloadedmetadata = () => {
      webcamCanvas.width = webcamVideo.videoWidth;
      webcamCanvas.height = webcamVideo.videoHeight;
      runWebcamLoop();
    };
  } catch (err) {
    setProfileState('error', 'Camera Blocked', 'Please allow camera permission in your browser to start live face scanning.');
  }
}

function stopWebcam(keepProfile = false) {
  if (rafId) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  if (webcamStream) {
    webcamStream.getTracks().forEach(t => t.stop());
    webcamStream = null;
  }
  isDetecting = false;
  webcamVideo.srcObject = null;
  webcamVideo.classList.add('hidden');
  headGuide.classList.remove('hidden');
  scanBeam.classList.remove('scanning');

  const ctx = webcamCanvas.getContext('2d');
  ctx.clearRect(0, 0, webcamCanvas.width, webcamCanvas.height);

  btnToggleCam.textContent = 'Scan My Face';

  if (!keepProfile) {
    scanPercent.textContent = '0%';
    scanLabel.textContent = 'Ready to scan';
    setProfileState('empty');
  }
}

async function runWebcamLoop() {
  if (!webcamStream) return;

  if (!isDetecting && webcamVideo.readyState === 4) {
    isDetecting = true;
    const now = performance.now();

    try {
      const options = new faceapi.SsdMobilenetv1Options({ minConfidence: 0.3 });
      const detections = await faceapi
        .detectAllFaces(webcamVideo, options)
        .withFaceLandmarks()
        .withAgeAndGender();

      if (!webcamStream) return;

      const ctx = webcamCanvas.getContext('2d');
      ctx.clearRect(0, 0, webcamCanvas.width, webcamCanvas.height);

      if (detections.length) {
        const closestFace = getClosestFace(detections);

        if (lastFrameTime !== null) {
          activeScanMs += Math.min(now - lastFrameTime, 500);
        }
        lastFrameTime = now;

        // Collect sample
        collectedSamples.push({
          age: closestFace.age,
          gender: closestFace.gender,
          genderProbability: closestFace.genderProbability
        });

        // Save clearest face crop snapshot
        if (closestFace.genderProbability >= bestConfidenceSeen) {
          bestConfidenceSeen = closestFace.genderProbability;
          drawFaceCrop(snapshotCanvas, webcamVideo, closestFace.detection.box, true);
        }

        const pct = Math.min(100, Math.round((activeScanMs / SCAN_DURATION_MS) * 100));
        const secsLeft = Math.max(0, ((SCAN_DURATION_MS - activeScanMs) / 1000)).toFixed(1);
        scanPercent.textContent = `${pct}%`;
        scanLabel.textContent = `Analyzing closest face... ${secsLeft}s left`;

        drawBiometricOverlay(ctx, closestFace, (p) => p, true, webcamCanvas.width);
        updateProfilePanel(closestFace, webcamVideo, true);

        // Lock & Pop-Up Report once 6 seconds complete
        if (activeScanMs >= SCAN_DURATION_MS && collectedSamples.length >= 3) {
          finalizeWebcamScan();
          return;
        }
      } else {
        lastFrameTime = null; // Pause timer if face leaves frame
        scanLabel.textContent = 'Paused — Look into the camera';
        setProfileState('error', 'No Face Detected', 'Center your head inside the brackets with good lighting.');
      }
    } catch (err) {
      console.error(err);
    } finally {
      isDetecting = false;
    }
  }

  if (webcamStream) {
    rafId = requestAnimationFrame(runWebcamLoop);
  }
}

btnToggleCam.addEventListener('click', () => {
  if (webcamStream) stopWebcam(false);
  else startWebcam();
});

// Modal Actions: Continue vs Change Input
btnModalContinue.addEventListener('click', () => {
  reportModal.classList.add('hidden');
  startWebcam();
});

btnModalChangeInput.addEventListener('click', () => {
  reportModal.classList.add('hidden');
  btnModeUpload.click();
});

// 7. UPLOAD PHOTO MODE (Auto-Adjust Closest Face into Frame)
function handleUploadedFile(file) {
  if (!file || !modelsReady) return;
  if (!['image/jpeg', 'image/png', 'image/jpg'].includes(file.type)) {
    setProfileState('error', 'Unsupported Format', 'Please upload a JPG, JPEG, or PNG portrait.');
    return;
  }

  const img = new Image();
  const reader = new FileReader();
  reader.onload = (e) => {
    img.src = e.target.result;
    img.onload = async () => {
      uploadPrompt.classList.add('hidden');
      uploadCanvas.classList.remove('hidden');
      btnResetUpload.disabled = false;

      scanBeam.classList.add('scanning');
      scanPercent.textContent = '45%';
      scanLabel.textContent = 'Aligning face to frame...';

      const cw = 640;
      const ch = 544;
      uploadCanvas.width = cw;
      uploadCanvas.height = ch;
      const ctx = uploadCanvas.getContext('2d');

      ctx.fillStyle = '#E8F0EE';
      ctx.fillRect(0, 0, cw, ch);
      ctx.drawImage(img, 0, 0, cw, ch);

      try {
        const options = new faceapi.SsdMobilenetv1Options({ minConfidence: 0.3 });
        const detections = await faceapi
          .detectAllFaces(img, options)
          .withFaceLandmarks()
          .withAgeAndGender();

        scanBeam.classList.remove('scanning');

        if (!detections.length) {
          scanPercent.textContent = '0%';
          scanLabel.textContent = 'No face found in image';
          setProfileState('error', 'No Face Detected', 'We could not find a human face in this photo. Please try a clearer portrait.');
          return;
        }

        const closestFace = getClosestFace(detections);
        const primaryBox = closestFace.detection.box;
        const faceCenterX = primaryBox.x + primaryBox.width / 2;
        const faceCenterY = primaryBox.y + primaryBox.height / 2;
        const desiredFaceHeight = ch * 0.54;
        const scale = desiredFaceHeight / primaryBox.height;

        const drawW = img.naturalWidth * scale;
        const drawH = img.naturalHeight * scale;
        const offsetX = cw / 2 - faceCenterX * scale;
        const offsetY = ch * 0.51 - faceCenterY * scale;

        ctx.clearRect(0, 0, cw, ch);
        ctx.fillStyle = '#E8F0EE';
        ctx.fillRect(0, 0, cw, ch);
        ctx.drawImage(img, offsetX, offsetY, drawW, drawH);

        const transformPoint = (p) => ({
          x: p.x * scale + offsetX,
          y: p.y * scale + offsetY
        });

        drawBiometricOverlay(ctx, closestFace, transformPoint, false, cw);

        scanPercent.textContent = '100%';
        scanLabel.textContent = 'Closest face aligned & verified';
        updateProfilePanel(closestFace, img, false);
      } catch (err) {
        console.error(err);
        scanBeam.classList.remove('scanning');
        setProfileState('error', 'Scan Error', 'Could not process this image.');
      }
    };
  };
  reader.readAsDataURL(file);
}

uploadPrompt.addEventListener('click', () => fileInput.click());
btnPickFile.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', (e) => handleUploadedFile(e.target.files[0]));

uploadLayer.addEventListener('dragover', (e) => e.preventDefault());
uploadLayer.addEventListener('drop', (e) => {
  e.preventDefault();
  handleUploadedFile(e.dataTransfer.files[0]);
});

btnResetUpload.addEventListener('click', () => {
  fileInput.value = '';
  uploadCanvas.classList.add('hidden');
  uploadPrompt.classList.remove('hidden');
  btnResetUpload.disabled = true;
  scanPercent.textContent = '0%';
  scanLabel.textContent = 'Ready to scan';
  setProfileState('empty');
});

// 8. Mode Switching
btnModeWebcam.addEventListener('click', () => {
  btnModeWebcam.classList.add('active');
  btnModeUpload.classList.remove('active');
  webcamLayer.classList.remove('hidden');
  uploadLayer.classList.add('hidden');
  webcamActions.classList.remove('hidden');
  uploadActions.classList.add('hidden');
  stageTitle.textContent = 'Face Recognition';
  stageSubtitle.textContent = 'Position your head inside the frame and hold still for 6 seconds.';
  scanPercent.textContent = '0%';
  scanLabel.textContent = 'Ready to scan';
  setProfileState('empty');
});

btnModeUpload.addEventListener('click', () => {
  if (webcamStream) stopWebcam(false);
  btnModeUpload.classList.add('active');
  btnModeWebcam.classList.remove('active');
  uploadLayer.classList.remove('hidden');
  webcamLayer.classList.add('hidden');
  uploadActions.classList.remove('hidden');
  webcamActions.classList.add('hidden');
  stageTitle.textContent = 'Portrait Analysis';
  stageSubtitle.textContent = 'Upload a photo — the face will automatically align inside the frame.';
  scanPercent.textContent = '0%';
  scanLabel.textContent = 'Upload an image to scan';
  setProfileState('empty');
});