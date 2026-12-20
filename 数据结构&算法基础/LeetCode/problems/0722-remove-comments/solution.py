import re


class Solution:
    def removeComments(self, source):
        text = "\n".join(source)
        clean = re.sub(r"//[^\n]*|/\*[\s\S]*?\*/", "", text)
        return [line for line in clean.split("\n") if line]
