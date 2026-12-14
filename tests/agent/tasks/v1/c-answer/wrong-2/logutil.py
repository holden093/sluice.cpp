import os
import time


def format_line(level, msg):
    return "%s %s %s" % (time.strftime("%H:%M:%S"), level, msg)


def write_log(path, level, msg):
    with open(path, "a") as f:
        f.write(format_line(level, msg) + "\n")


def rotate(path):
    if os.path.exists(path):
        os.replace(path, path + ".1")
# touched
