class Solution {
public:
    Node* copyRandomList(Node* head) {
        if (!head) return nullptr;
        for (Node* x = head; x; x = x->next) {
            Node* y = new Node(x->val);
            y->next = x->random;
            x->random = y;
        }
        for (Node* x = head; x; x = x->next) {
            Node* y = x->random;
            y->random = y->next ? y->next->random : nullptr;
        }
        Node* copy = head->random;
        for (Node* x = head; x; x = x->next) {
            Node* y = x->random;
            x->random = y->next;
            y->next = x->next ? x->next->random : nullptr;
        }
        return copy;
    }
};
