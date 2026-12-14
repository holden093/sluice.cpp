import logutil

LOG = "app.log"


def main():
    logutil.rotate(LOG)
    logutil.write_log(LOG, "INFO", "started")
    print(logutil.format_line("INFO", "done"))


if __name__ == "__main__":
    main()
