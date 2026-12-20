class Solution:
    def maskPII(self, s):
        if "@" in s:
            user, domain = s.lower().split("@")
            return user[0] + "*****" + user[-1] + "@" + domain
        digits = "".join(c for c in s if c.isdigit())
        prefix = "+" + "*" * (len(digits) - 10) + "-" if len(digits) > 10 else ""
        return prefix + "***-***-" + digits[-4:]
