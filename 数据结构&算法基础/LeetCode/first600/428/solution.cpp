class Codec {
public:
    string serialize(Node* root) {
        if (!root) return "";
        string data = to_string(root->val);
        queue<Node*> q;
        q.push(root);
        while (!q.empty()) {
            auto p = q.front();
            q.pop();
            data += " " + to_string(p->children.size());
            for (auto c : p->children) {
                q.push(c);
                data += " " + to_string(c->val);
            }
        }
        return data;
    }
    Node* deserialize(string data) {
        istringstream in(data);
        int val;
        if (!(in >> val)) return nullptr;
        Node* root = new Node(val);
        queue<Node*> q;
        q.push(root);
        while (!q.empty()) {
            auto p = q.front();
            q.pop();
            int k;
            in >> k;
            while (k--) {
                in >> val;
                auto c = new Node(val);
                p->children.push_back(c);
                q.push(c);
            }
        }
        return root;
    }
};
