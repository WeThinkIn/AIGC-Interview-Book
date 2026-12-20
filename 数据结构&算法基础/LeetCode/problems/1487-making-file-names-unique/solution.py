class Solution:
    def getFolderNames(self, names):
        next_id = {}
        out = []
        for s in names:
            candidate = s
            if s in next_id:
                i = next_id[s]
                while f"{s}({i})" in next_id:
                    i += 1
                next_id[s] = i + 1
                candidate = f"{s}({i})"
            next_id[candidate] = 1
            out.append(candidate)
        return out
