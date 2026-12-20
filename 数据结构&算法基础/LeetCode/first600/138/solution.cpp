class Solution {
public:
    Node* copyRandomList(Node* head) {
        for (Node* p = head; p != nullptr;) {
            Node* copy = new Node(p->val);
            copy->next = p->next;
            p->next = copy;
            p = copy->next;
        }
        for (Node* p = head; p != nullptr; p = p->next->next)
            if (p->random != nullptr) p->next->random = p->random->next;
        Node* result = head == nullptr ? nullptr : head->next;
        for (Node* p = head; p != nullptr;) {
            Node* copy = p->next;
            p->next = copy->next;
            copy->next = p->next == nullptr ? nullptr : p->next->next;
            p = p->next;
        }
        return result;
    }
};
