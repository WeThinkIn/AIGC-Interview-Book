class Solution {
public:
    vector<int> postorder(Node* root) {
        vector<int> ans;
        if (!root) return ans;
        vector<Node*> st{root};
        while (!st.empty()) {
            auto p = st.back();
            st.pop_back();
            ans.push_back(p->val);
            for (auto child : p->children)
                st.push_back(child);
        }
        reverse(ans.begin(), ans.end());
        return ans;
    }
};
