class Solution:
    def numUniqueEmails(self, emails):
        seen = set()
        for mail in emails:
            local, domain = mail.split("@")
            seen.add((local.partition("+")[0].replace(".", ""), domain))
        return len(seen)
