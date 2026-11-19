;nyquist plug-in
;version 4
;type analyze
;name "AudioSR Bridge - Queue Selection"
;action "Writing selected audio to the AudioSR queue..."
;author "AudioSR Bridge"
;release 0.1.0
;copyright "Released under the MIT License"
;control output-file "Queue WAV (choose an unused name)" file "" "*home*/AudacityAudioSR/inbox/job.wav" "WAV files|*.wav" "save,overwrite"

;; Audacity runs analyze plug-ins once per selected track. Select exactly one
;; mono or stereo track. This plug-in never modifies the project.
(if (/= (get '*track* 'index) 1)
    "AudioSR: select only one audio track, then queue it again."
    (if (or (< (length output-file) 4)
            (not (string-equal (subseq output-file (- (length output-file) 4)) ".wav")))
        "AudioSR: queue file must end in .wav."
        (let ((existing (open output-file)))
          (if existing
              (progn
                (close existing)
                "AudioSR: that WAV already exists. Choose an unused name; nothing was overwritten.")
              (progn
                (s-save *track* ny:all output-file
                        :format snd-head-Wave :mode snd-mode-float :bits 32)
                ;; The sidecar appears only after the WAV has been fully written.
                (let ((ready (open (strcat output-file ".ready") :direction :output)))
                  (if ready
                      (progn
                        (format ready "audiosr-queue-v1~%")
                        (close ready)
                        (format nil "Queued: ~a~%Run the companion worker, then import its finished WAV as a new track." output-file))
                      (format nil "WAV written, but could not create .ready marker: ~a" output-file))))))))
