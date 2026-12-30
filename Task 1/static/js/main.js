document.addEventListener("DOMContentLoaded", () => {
  const btnStart = document.getElementById("btnStartSession");
  const btnStop = document.getElementById("btnStopSession");
  const courseSelect = document.getElementById("sessionCourseSelect");
  const statusBar = document.getElementById("detectionStatusBar");

  if (btnStart) {
    btnStart.addEventListener("click", async () => {
      const courseId = courseSelect ? courseSelect.value : null;
      const res = await fetch("/api/session/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ course_id: courseId ? Number(courseId) : null }),
      });
      const data = await res.json();
      if (statusBar) statusBar.textContent = data.message || data.error;
    });
  }

  if (btnStop) {
    btnStop.addEventListener("click", async () => {
      const res = await fetch("/api/session/stop", { method: "POST" });
      const data = await res.json();
      if (statusBar) statusBar.textContent = data.message || "Session stopped.";
    });
  }

  // Dashboard Browser vs Server Feed mode
  const btnModeBrowser = document.getElementById("btnModeBrowser");
  const btnModeServer = document.getElementById("btnModeServer");
  const browserCamWrap = document.getElementById("browserCamWrap");
  const serverVideoFeed = document.getElementById("serverVideoFeed");

  if (btnModeBrowser && btnModeServer) {
    btnModeBrowser.addEventListener("click", () => {
      browserCamWrap.style.display = "block";
      serverVideoFeed.style.display = "none";
      serverVideoFeed.removeAttribute("src");
      btnModeBrowser.classList.replace("btn-outline", "btn-primary");
      btnModeServer.classList.replace("btn-primary", "btn-outline");
    });
    btnModeServer.addEventListener("click", async () => {
      browserCamWrap.style.display = "none";
      serverVideoFeed.style.display = "block";
      if (!serverVideoFeed.getAttribute("src")) {
        serverVideoFeed.src = serverVideoFeed.dataset.src;
      }
      btnModeServer.classList.replace("btn-outline", "btn-primary");
      btnModeBrowser.classList.replace("btn-primary", "btn-outline");
      const courseId = courseSelect ? courseSelect.value : null;
      await fetch("/api/session/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ course_id: courseId ? Number(courseId) : null }),
      });
    });
  }

  // Fast Browser Webcam Recognition Loop with Canvas Overlay
  const btnEnableBrowserCam = document.getElementById("btnEnableBrowserCam");
  const videoOverlayWrap = document.getElementById("videoOverlayWrap");
  const browserVideo = document.getElementById("browserVideo");
  const overlayCanvas = document.getElementById("overlayCanvas");
  const annotatedPreview = document.getElementById("annotatedPreview");
  const browserCamPrompt = document.getElementById("browserCamPrompt");
  let recognitionActive = false;

  if (btnEnableBrowserCam && browserVideo) {
    btnEnableBrowserCam.addEventListener("click", async () => {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        if (statusBar) {
          statusBar.textContent =
            "Browser webcam requires http://127.0.0.1:5000 or HTTPS. Switch to 'Server Feed' or open http://127.0.0.1:5000.";
        }
        return;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        });
        browserVideo.srcObject = stream;
        browserCamPrompt.style.display = "none";
        annotatedPreview.style.display = "none";
        if (videoOverlayWrap) videoOverlayWrap.style.display = "block";

        recognitionActive = true;
        const captureCanvas = document.createElement("canvas");

        const loopRecognize = async () => {
          if (!recognitionActive) return;
          if (browserVideo.videoWidth > 0) {
            const targetW = Math.min(480, browserVideo.videoWidth);
            const scale = targetW / browserVideo.videoWidth;
            const targetH = Math.round(browserVideo.videoHeight * scale);
            captureCanvas.width = targetW;
            captureCanvas.height = targetH;
            captureCanvas.getContext("2d").drawImage(browserVideo, 0, 0, targetW, targetH);
            const dataUrl = captureCanvas.toDataURL("image/jpeg", 0.72);
            try {
              const data = await sendFrameForRecognition(dataUrl, false);
              drawOverlayBoxes(data.detections || [], targetW, targetH);
            } catch (_) {}
          }
          if (recognitionActive) setTimeout(loopRecognize, 300);
        };
        setTimeout(loopRecognize, 350);
      } catch (err) {
        if (statusBar) statusBar.textContent = "Webcam access denied or unavailable: " + err.message;
      }
    });
  }

  function drawOverlayBoxes(detections, frameW, frameH) {
    if (!overlayCanvas || !browserVideo) return;
    overlayCanvas.width = browserVideo.clientWidth || frameW;
    overlayCanvas.height = browserVideo.clientHeight || frameH;
    const ctx = overlayCanvas.getContext("2d");
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

    const sx = overlayCanvas.width / frameW;
    const sy = overlayCanvas.height / frameH;

    detections.forEach((d) => {
      if (!d.bbox) return;
      const [bx, by, bw, bh] = d.bbox;
      const x = bx * sx;
      const y = by * sy;
      const w = bw * sx;
      const h = bh * sy;
      const isKnown = d.student_id !== null;
      const color = isKnown ? "#22c55e" : "#ef4444";
      const label = isKnown
        ? `Attendance Marked: ${d.student_name} (${Math.round(d.confidence * 100)}%)`
        : `Unknown (${Math.round(d.confidence * 100)}%)`;

      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.strokeRect(x, y, w, h);

      ctx.font = "600 13px sans-serif";
      const textW = ctx.measureText(label).width + 12;
      const labelY = Math.max(24, y);
      ctx.fillStyle = color;
      ctx.fillRect(x, labelY - 24, textW, 24);
      ctx.fillStyle = "#0b1120";
      ctx.fillText(label, x + 6, labelY - 7);
    });

    const markedList = detections.filter((d) => d.student_id !== null);
    if (markedList.length > 0) {
      const bannerText = `Attendance Marked: ${markedList.map((d) => d.student_name).join(", ")}`;
      ctx.font = "700 15px sans-serif";
      const bw = ctx.measureText(bannerText).width + 24;
      ctx.fillStyle = "rgba(34, 197, 94, 0.92)";
      ctx.fillRect(12, 12, bw, 32);
      ctx.fillStyle = "#052e16";
      ctx.fillText(bannerText, 24, 33);
    }
  }

  // Snapshot Upload Recognition
  const snapshotUpload = document.getElementById("snapshotUpload");
  if (snapshotUpload) {
    snapshotUpload.addEventListener("change", async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const fd = new FormData();
      fd.append("image", file);
      if (courseSelect) fd.append("course_id", courseSelect.value);
      const res = await fetch("/api/recognize_frame", { method: "POST", body: fd });
      const data = await res.json();
      if (data.annotated_image && annotatedPreview) {
        browserCamPrompt.style.display = "none";
        if (videoOverlayWrap) videoOverlayWrap.style.display = "none";
        annotatedPreview.src = data.annotated_image;
        annotatedPreview.style.display = "block";
      }
      updateDashboardFromRecognition(data);
    });
  }

  async function sendFrameForRecognition(imageBase64, returnImage = false) {
    const res = await fetch("/api/recognize_frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image_base64: imageBase64,
        course_id: courseSelect ? Number(courseSelect.value) : null,
        return_image: returnImage,
      }),
    });
    const data = await res.json();
    updateDashboardFromRecognition(data);
    return data;
  }

  function renderEvents(events) {
    const list = document.getElementById("eventsList");
    if (!list || !events) return;
    if (events.length === 0) {
      list.innerHTML = '<p class="muted">No recognition events recorded yet.</p>';
      return;
    }
    list.innerHTML = events
      .map(
        (ev) => `
      <div class="event-row event-${ev.event_type}">
        <div class="event-badge">${ev.event_type.replaceAll("_", " ").toUpperCase()}</div>
        <div class="event-body">
          <div class="event-msg">${ev.message}</div>
          <div class="event-meta">${ev.created_at.slice(0, 19).replace("T", " ")} &middot; Conf: ${(ev.confidence * 100).toFixed(1)}%</div>
        </div>
      </div>`
      )
      .join("");
  }

  function renderTodayRecords(records) {
    const tbody = document.getElementById("todayRecordsBody");
    if (!tbody || !records) return;
    if (records.length === 0) {
      tbody.innerHTML = '<tr><td colspan="6" class="muted">No attendance marked today yet.</td></tr>';
      return;
    }
    tbody.innerHTML = records
      .map(
        (r) => `
      <tr>
        <td><code>${r.roll_number}</code></td>
        <td>${r.student_name}</td>
        <td>${r.course_code}</td>
        <td>${r.marked_at.slice(11, 19)}</td>
        <td>${(r.confidence * 100).toFixed(1)}%</td>
        <td>
          <button type="button" class="btn btn-sm btn-danger btn-remove-attendance" data-id="${r.id}">Remove</button>
        </td>
      </tr>`
      )
      .join("");
  }

  function updateKpis(stats) {
    if (!stats) return;
    const elTotal = document.getElementById("kpiTotalStudents");
    const elPres = document.getElementById("kpiPresentToday");
    const elRate = document.getElementById("kpiTodayRate");
    const elLow = document.getElementById("kpiLowCount");
    if (elTotal) elTotal.textContent = stats.total_students;
    if (elPres) elPres.textContent = stats.present_today;
    if (elRate) elRate.textContent = stats.today_rate + "%";
    if (elLow) elLow.textContent = stats.low_attendance_count;
  }

  function updateDashboardFromRecognition(data) {
    if (!data) return;
    updateKpis(data.stats);
    if (data.today_records) renderTodayRecords(data.today_records);
    if (statusBar && data.detections) {
      statusBar.classList.remove("status-success", "status-warning");
      const marked = data.detections.filter((d) => d.student_id !== null);
      if (marked.length > 0) {
        statusBar.classList.add("status-success");
        statusBar.textContent = marked
          .map((d) => `Attendance Marked: ${d.student_name} (${d.roll_number}) - ${Math.round(d.confidence * 100)}%`)
          .join(" | ");
      } else if (data.detections.length > 0) {
        statusBar.classList.add("status-warning");
        statusBar.textContent = `Face detected, not recognized (${Math.round(data.detections[0].confidence * 100)}%). Register student first.`;
      } else {
        statusBar.textContent = "Scanning... No faces detected in frame.";
      }
    }
  }

  // Event delegation for removing attendance on Dashboard and Reports
  document.addEventListener("click", async (e) => {
    const btn = e.target.closest(".btn-remove-attendance");
    if (!btn) return;
    const id = btn.dataset.id;
    if (!confirm("Remove this attendance record?")) return;
    const res = await fetch(`/api/attendance/${id}`, { method: "DELETE" });
    const data = await res.json();
    if (!res.ok) {
      alert(data.error || "Could not remove attendance.");
      return;
    }
    if (document.getElementById("todayRecordsBody")) {
      updateKpis(data.stats);
      renderTodayRecords(data.today_records);
      if (statusBar) statusBar.textContent = data.message;
    } else {
      window.location.reload();
    }
  });

  // Poll /api/stats on dashboard so Server Feed & Browser Feed stay synced
  if (document.getElementById("eventsList")) {
    setInterval(async () => {
      try {
        const res = await fetch("/api/stats");
        if (!res.ok) return;
        const data = await res.json();
        updateKpis(data.stats);
        renderEvents(data.recent_events);
        renderTodayRecords(data.today_records);
      } catch (_) {}
    }, 3000);
  }

  // Student Registration Page
  const regForm = document.getElementById("registerStudentForm");
  const btnCaptureRegCam = document.getElementById("btnCaptureRegCam");
  const btnCaptureServerCam = document.getElementById("btnCaptureServerCam");
  const regVideo = document.getElementById("regVideo");
  const btnTakeSnapshot = document.getElementById("btnTakeSnapshot");
  const regCanvas = document.getElementById("regCanvas");
  const regImageBase64 = document.getElementById("regImageBase64");
  const regPreviewImg = document.getElementById("regPreviewImg");
  const studentPhotoFile = document.getElementById("studentPhotoFile");
  let regStream = null;

  if (studentPhotoFile && regPreviewImg) {
    studentPhotoFile.addEventListener("change", (e) => {
      const file = e.target.files[0];
      if (!file) return;
      regImageBase64.value = "";
      regPreviewImg.src = URL.createObjectURL(file);
      regPreviewImg.style.display = "block";
    });
  }

  if (btnCaptureRegCam && regVideo) {
    btnCaptureRegCam.addEventListener("click", async () => {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        alert("Browser webcam requires http://127.0.0.1:5000 (not 192.168.x.x). Use 'Server Webcam' or open http://127.0.0.1:5000.");
        return;
      }
      try {
        regStream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        });
        regVideo.srcObject = regStream;
        regVideo.style.display = "block";
        btnTakeSnapshot.style.display = "inline-flex";
      } catch (err) {
        alert("Unable to access browser webcam: " + err.message);
      }
    });
  }

  if (btnTakeSnapshot && regVideo) {
    btnTakeSnapshot.addEventListener("click", () => {
      regCanvas.width = regVideo.videoWidth;
      regCanvas.height = regVideo.videoHeight;
      regCanvas.getContext("2d").drawImage(regVideo, 0, 0);
      const dataUrl = regCanvas.toDataURL("image/jpeg", 0.9);
      regImageBase64.value = dataUrl;
      if (regPreviewImg) {
        regPreviewImg.src = dataUrl;
        regPreviewImg.style.display = "block";
      }
      if (regStream) {
        regStream.getTracks().forEach((t) => t.stop());
        regStream = null;
      }
      regVideo.style.display = "none";
      btnTakeSnapshot.style.display = "none";
    });
  }

  if (btnCaptureServerCam) {
    btnCaptureServerCam.addEventListener("click", async () => {
      btnCaptureServerCam.textContent = "Capturing...";
      try {
        const res = await fetch("/api/camera/snapshot");
        const data = await res.json();
        if (!res.ok) {
          alert(data.error || "Server webcam failed.");
          return;
        }
        regImageBase64.value = data.image_base64;
        if (regPreviewImg) {
          regPreviewImg.src = data.image_base64;
          regPreviewImg.style.display = "block";
        }
      } catch (err) {
        alert("Server webcam error: " + err.message);
      } finally {
        btnCaptureServerCam.textContent = "Server Webcam";
      }
    });
  }

  if (regForm) {
    regForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const fd = new FormData(regForm);
      const res = await fetch("/api/students", { method: "POST", body: fd });
      const data = await res.json();
      const out = document.getElementById("registerResult");
      out.style.display = "block";
      if (res.ok) {
        out.textContent = `Registered ${data.student.full_name} (${data.student.roll_number}). Reloading...`;
        setTimeout(() => window.location.reload(), 900);
      } else {
        out.textContent = data.error || "Registration failed.";
      }
    });
  }

  const addCourseForm = document.getElementById("addCourseForm");
  if (addCourseForm) {
    addCourseForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const fd = new FormData(addCourseForm);
      const res = await fetch("/api/courses", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(Object.fromEntries(fd.entries())),
      });
      if (res.ok) window.location.reload();
      else {
        const err = await res.json();
        alert(err.error || "Failed to add course");
      }
    });
  }

  document.querySelectorAll(".btn-delete-student").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!confirm("Delete this student and all attendance records?")) return;
      const id = btn.dataset.id;
      const res = await fetch(`/api/students/${id}`, { method: "DELETE" });
      if (res.ok) window.location.reload();
    });
  });
});
