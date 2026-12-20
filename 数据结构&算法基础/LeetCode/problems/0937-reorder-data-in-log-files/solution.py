class Solution:
    def reorderLogFiles(self, logs):
        def key(line):
            name, text = line.split(" ", 1)
            return (1,) if text[0].isdigit() else (0, text, name)

        return sorted(logs, key=key)
