**Date- 30/10/2026**
CSI Hardware setup
Using official espressif repositiory

**date-22/11/2026**
RUview setup 
Esp32 incompatibiltiy issues. 
Models stufF.

**date-26/11/2026**
Symptom: csi_data_read_parse.py reports incorrect element counts and incomplete CSI data.
Reason: PyQt consumes considerable CPU resources while rendering graphs. The computer may not read the serial buffer quickly enough, resulting in corrupted data.
Documented suggestion: Increase the serial baud rate.

  File "C:\Users\pbapa\OneDrive\SEM3-PRO\csi_working_testing\esp-csi\examples\get-started\tools\csi_data_read_parse.py", line 213, in csi_data_read_parse
    csi_data_len = int (csi_data[-3])
                   ^^^^^^^^^^^^^^^^^^
ValueError: invalid literal for int() with base 10: ''

**date-27/11/2026**
I need to compare the baud rate configured in  ESP32 firmware with the baud rate used by Python. Both must match.
The Python scripts currently use 921600, but i haven't verified the firmware setting yet.


**date-30/11/26**
Readings on csi and firmware settings.
CSV file collected and graph collected.
