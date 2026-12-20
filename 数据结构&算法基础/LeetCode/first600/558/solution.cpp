class Solution {
public:
    Node* intersect(Node* quadTree1, Node* quadTree2) {
        Node* a = quadTree1;
        Node* b = quadTree2;
        if (a->isLeaf) return a->val ? a : b;
        if (b->isLeaf) return b->val ? b : a;
        Node* tl = intersect(a->topLeft, b->topLeft);
        Node* tr = intersect(a->topRight, b->topRight);
        Node* bl = intersect(a->bottomLeft, b->bottomLeft);
        Node* br = intersect(a->bottomRight, b->bottomRight);
        if (tl->isLeaf && tr->isLeaf && bl->isLeaf && br->isLeaf && tl->val == tr->val &&
            tl->val == bl->val && tl->val == br->val)
            return tl;
        return new Node(false, false, tl, tr, bl, br);
    }
};
