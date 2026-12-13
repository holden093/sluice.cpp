import argparse

p = argparse.ArgumentParser(description="Print a greeting.")
p.add_argument("name", help="who to greet")
p.add_argument("--times", type=int, default=1, help="how many times")
a = p.parse_args()
for _ in range(a.times):
    line = "Hello, %s!" % a.name
    print(line)
