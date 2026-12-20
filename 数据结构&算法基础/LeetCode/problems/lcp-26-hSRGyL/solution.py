class Solution:
    def navigation(self, root) -> int:
        graph = {}
        stack = [root]
        while stack:
            node = stack.pop()
            graph.setdefault(node.val, [])
            for child in (node.left, node.right):
                if child is not None:
                    graph[node.val].append(child.val)
                    graph[child.val] = [node.val]
                    stack.append(child)
        ends = {}
        for leaf, neighbors in graph.items():
            if len(neighbors) != 1:
                continue
            previous, cur = leaf, neighbors[0]
            while len(graph[cur]) == 2:
                x, y = graph[cur]
                previous, cur = cur, y if x == previous else x
            if len(graph[cur]) == 1:
                return 1
            ends[cur] = ends.get(cur, 0) + 1
        return sum(count - 1 for count in ends.values())
