import a
import b
import util

u = {"name": "ann lee"}
assert util.fetch_name(u) == "Ann Lee"
assert a.hello(u) == "Hello Ann Lee"
assert b.bye(u) == "Bye Ann Lee"
print("ok")
