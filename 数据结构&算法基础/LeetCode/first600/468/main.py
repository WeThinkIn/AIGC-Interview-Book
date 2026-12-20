class Solution:
    def validIPAddress(self, queryIP):
        if "." in queryIP:
            parts = queryIP.split(".")
            if len(parts) == 4 and all(
                1 <= len(x) <= 3
                and x.isascii()
                and x.isdigit()
                and (len(x) == 1 or x[0] != "0")
                and int(x) <= 255
                for x in parts
            ):
                return "IPv4"
        elif ":" in queryIP:
            parts = queryIP.split(":")
            if len(parts) == 8 and all(
                1 <= len(x) <= 4 and all(c in "0123456789abcdefABCDEF" for c in x)
                for x in parts
            ):
                return "IPv6"
        return "Neither"
