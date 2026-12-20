class Solution:
    def evolutionaryRecord(self, parents):
        children = [[] for _ in parents]
        for i in range(len(parents) - 1, 0, -1):
            code = "0" + "".join(sorted(children[i])) + "1"
            children[i].clear()
            children[parents[i]].append(code)
        return "".join(sorted(children[0])).rstrip("1")
