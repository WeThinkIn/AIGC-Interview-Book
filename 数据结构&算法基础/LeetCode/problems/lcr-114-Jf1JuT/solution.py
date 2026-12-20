class Solution:
    def alienOrder(self, words):
        graph = {c: set() for word in words for c in word}
        degree = dict.fromkeys(graph, 0)
        for a, b in zip(words, words[1:]):
            for x, y in zip(a, b):
                if x != y:
                    if y not in graph[x]:
                        graph[x].add(y)
                        degree[y] += 1
                    break
            else:
                if len(a) > len(b):
                    return ""
        order = [c for c, d in degree.items() if d == 0]
        for c in order:
            for v in graph[c]:
                degree[v] -= 1
                if degree[v] == 0:
                    order.append(v)
        return "".join(order) if len(order) == len(graph) else ""
