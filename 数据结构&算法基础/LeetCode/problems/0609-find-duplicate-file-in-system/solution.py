from collections import defaultdict


class Solution:
    def findDuplicate(self, paths):
        files = defaultdict(list)
        for entry in paths:
            folder, *parts = entry.split()
            for item in parts:
                name, _, content = item.partition("(")
                files[content[:-1]].append(folder + "/" + name)
        return [group for group in files.values() if len(group) > 1]
