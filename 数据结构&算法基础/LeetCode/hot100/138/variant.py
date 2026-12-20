class Solution:
    def copyRandomList(self, head):
        class Clones(dict):
            def __missing__(self, node):
                clone = self[node] = Node(node.val)
                return clone

        clones = Clones({None: None})
        p = head
        while p:
            clone = clones[p]
            clone.random = clones[p.random]
            clone.next = clones[p.next]
            p = p.next
        return clones[head]
