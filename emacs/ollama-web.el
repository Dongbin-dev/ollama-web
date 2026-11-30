;;; ollama-web.el --- Run the ollama-web chat in vterm and send it text  -*- lexical-binding: t; -*-

;; Commands:
;;   M-x ollama-web              open the chat in a vterm buffer (or go back to it); with C-u, continue
;;                               the most recent chat (--resume)
;;   M-x ollama-web-send-region  paste the region, or the whole buffer, into the chat as one message,
;;                               labeled with its file and lines; then type your question and press Return
;;   M-x ollama-web-send-file    put this buffer's file path into the chat: the model reads code files
;;                               with its tools, and images and PDFs are attached
;;
;; Text is sent as a bracketed paste, so it stays one message however many lines it has.  It waits
;; for the chat's ">>> " prompt first: a paste sent while the model is answering would arrive as
;; separate lines.

;;; Code:

(require 'subr-x)
(require 'vterm)

(defgroup ollama-web nil
  "The local Ollama chat (ollama-web) in vterm."
  :group 'tools)

(defcustom ollama-web-command (expand-file-name "~/code/ollama-web/ollama-web")
  "Command line that starts the chat."
  :type 'string)

(defconst ollama-web-buffer-name "*ollama-web*")

(defun ollama-web--buffer ()
  "The chat's buffer, if its process is still running."
  (let ((buf (get-buffer ollama-web-buffer-name)))
    (and buf (process-live-p (get-buffer-process buf)) buf)))

(defun ollama-web--at-prompt-p (buf)
  "Whether the chat in BUF shows its input prompt.
That is \">>> \", or \"... \" on a later line of a message."
  (with-current-buffer buf
    (save-excursion
      (goto-char (point-max))
      (skip-chars-backward " \t\n")
      (beginning-of-line)
      (looking-at "\\(>>>\\|\\.\\.\\.\\) "))))

(defun ollama-web--wait-for-prompt (buf)
  "Wait up to a minute for the chat in BUF to show its prompt."
  (let ((deadline (+ (float-time) 60)))
    (while (and (not (ollama-web--at-prompt-p buf)) (< (float-time) deadline))
      (accept-process-output (get-buffer-process buf) 0.2))
    (unless (ollama-web--at-prompt-p buf)
      (user-error "The ollama-web chat isn't at its prompt (still answering?)"))))

(defun ollama-web--send (text)
  "Paste TEXT into the chat at its prompt, then show the chat."
  (let ((buf (save-window-excursion (ollama-web))))
    (ollama-web--wait-for-prompt buf)
    (with-current-buffer buf
      (vterm-send-string text t))  ; t: as a bracketed paste
    (pop-to-buffer-same-window buf)))

;;;###autoload
(defun ollama-web (&optional resume)
  "Open the ollama-web chat in a vterm buffer, starting it if needed.
Return the buffer.  With RESUME (\\[universal-argument]), a newly started chat
continues the most recent one."
  (interactive "P")
  (let ((buf (ollama-web--buffer)))
    (unless buf
      (when-let* ((old (get-buffer ollama-web-buffer-name)))
        (kill-buffer old))  ; a chat that has exited
      (let ((vterm-shell (concat ollama-web-command (if resume " --resume" ""))))
        (setq buf (vterm ollama-web-buffer-name))))
    (pop-to-buffer-same-window buf)
    buf))

;;;###autoload
(defun ollama-web-send-region (beg end)
  "Paste the text from BEG to END into the chat as one message.
Interactively, that's the region, or else the whole buffer.  The text is
labeled with its file and lines; type a question after it."
  (interactive (if (use-region-p)
                   (list (region-beginning) (region-end))
                 (list (point-min) (point-max))))
  (let* ((text (string-trim-right (buffer-substring-no-properties beg end)))
         (where (if buffer-file-name
                    (format "From %s, lines %d-%d:" (abbreviate-file-name buffer-file-name)
                            (line-number-at-pos beg)
                            ;; A region ending at the start of a line doesn't include that line.
                            (line-number-at-pos (if (and (> end beg) (save-excursion (goto-char end) (bolp)))
                                                    (1- end)
                                                  end)))
                  (format "From the buffer %s:" (buffer-name)))))
    (deactivate-mark)
    (ollama-web--send (concat where "\n" text "\n"))))

;;;###autoload
(defun ollama-web-send-file ()
  "Put this buffer's file path into the chat, for the model to read.
Code files are read with the model's tools; images and PDFs are attached."
  (interactive)
  (unless buffer-file-name
    (user-error "This buffer isn't visiting a file"))
  (ollama-web--send (concat (abbreviate-file-name buffer-file-name) " ")))

(provide 'ollama-web)
;;; ollama-web.el ends here
