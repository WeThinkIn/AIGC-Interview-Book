class Solution:
    def cloneGraph(self, node):
        if node is None:
            return None
        copies = [None] * 101
        copies[node.val] = Node(node.val)
        pending = [node]
        for source in pending:
            neighbors = copies[source.val].neighbors
            for nxt in source.neighbors:
                v = nxt.val
                if copies[v] is None:
                    copies[v] = Node(v)
                    pending.append(nxt)
                neighbors.append(copies[v])
        return copies[node.val]
