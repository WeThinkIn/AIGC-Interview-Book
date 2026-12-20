// Standalone support types and JSON output for the local exercises.
#include <algorithm>
#include <array>
#include <bitset>
#include <cassert>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <list>
#include <map>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <stack>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
using namespace std;
string fileData;
size_t fileIndex = 0;
int read4(char* buf) {
    int count = 0;
    while (count < 4 && fileIndex < fileData.size()) buf[count++] = fileData[fileIndex++];
    return count;
}
vector<vector<int>> relations;
bool knows(int a, int b) { return relations.at(a).at(b); }
class Robot {
    vector<vector<int>> area;
    int r, c, dir = 0, visits = 0;

   public:
    Robot(vector<vector<int>> grid, int i, int j) : area(grid), r(i), c(j) {}
    bool move() {
        int d[] = {-1, 0, 1, 0, -1};
        int x = r + d[dir], y = c + d[dir + 1];
        if (x < 0 || x >= area.size() || y < 0 || y >= area[x].size() || area[x][y] == 0)
            return false;
        r = x;
        c = y;
        return true;
    }
    void turnRight() { dir = (dir + 1) % 4; }
    void turnLeft() { dir = (dir + 3) % 4; }
    void clean() {
        if (area[r][c] != 1) throw runtime_error("cell revisited");
        area[r][c] = 2;
        visits++;
    }
    bool cleaned(int expected) const { return visits == expected; }
};
struct ListNode {
    int val;
    ListNode* next;
    ListNode(int v = 0, ListNode* p = nullptr) : val(v), next(p) {}
};
struct TreeNode {
    int val;
    TreeNode *left, *right;
    TreeNode(int v = 0, TreeNode* l = nullptr, TreeNode* r = nullptr)
        : val(v), left(l), right(r) {}
};
struct Node {
    int val;
    Node *left = nullptr, *right = nullptr, *next = nullptr, *random = nullptr, *prev = nullptr,
         *child = nullptr, *parent = nullptr;
    vector<Node*> children, neighbors;
    bool isLeaf = false;
    Node *topLeft = nullptr, *topRight = nullptr, *bottomLeft = nullptr, *bottomRight = nullptr;
    Node(int v = 0) : val(v) {}
    Node(int v, vector<Node*> kids) : val(v), children(kids), neighbors(kids) {}
    Node(int v, Node* l, Node* r, Node* n = nullptr) : val(v), left(l), right(r), next(n) {}
    Node(bool v, bool leaf, Node* a = nullptr, Node* b = nullptr, Node* c = nullptr,
         Node* d = nullptr)
        : val(v), isLeaf(leaf), topLeft(a), topRight(b), bottomLeft(c), bottomRight(d) {}
};
class NestedInteger {
    optional<int> value;
    vector<NestedInteger> data;

   public:
    NestedInteger() = default;
    NestedInteger(int v) : value(v) {}
    bool isInteger() const { return value.has_value(); }
    int getInteger() const { return value.value(); }
    void setInteger(int v) {
        data.clear();
        value = v;
    }
    void add(const NestedInteger& v) {
        value.reset();
        data.push_back(v);
    }
    const vector<NestedInteger>& getList() const { return data; }
};
NestedInteger nestedOf(vector<NestedInteger> v) {
    NestedInteger item;
    for (auto& x : v) item.add(x);
    return item;
}
class Iterator {
    vector<int> nums;
    size_t pos = 0;

   public:
    Iterator(const vector<int>& data) : nums(data) {}
    int next() { return nums.at(pos++); }
    bool hasNext() const { return pos < nums.size(); }
};
ListNode* listOf(const vector<int>& data, ListNode* tail = nullptr) {
    for (auto it = data.rbegin(); it != data.rend(); ++it) tail = new ListNode(*it, tail);
    return tail;
}
ListNode* advanceNode(ListNode* p, int count) {
    if (count < 0) return nullptr;
    while (count-- > 0 && p) p = p->next;
    return p;
}
template <class T = TreeNode>
T* treeOf(vector<optional<int>> data) {
    if (data.empty() || !data[0]) return nullptr;
    T* root = new T(*data[0]);
    queue<T*> q;
    q.push(root);
    int i = 1;
    while (i < data.size()) {
        T* p = q.front();
        q.pop();
        for (T** slot : {&p->left, &p->right}) {
            if (i < data.size() && data[i]) {
                *slot = new T(*data[i]);
                q.push(*slot);
            }
            i++;
        }
    }
    return root;
}
TreeNode* lookupNode(TreeNode* root, int val) {
    if (!root || root->val == val) return root;
    auto p = lookupNode(root->left, val);
    return p ? p : lookupNode(root->right, val);
}
template <class T>
vector<optional<int>> treeData(T* p) {
    vector<optional<int>> out;
    queue<T*> q;
    q.push(p);
    while (!q.empty()) {
        T* cur = q.front();
        q.pop();
        if (cur) {
            out.push_back(cur->val);
            q.push(cur->left);
            q.push(cur->right);
        } else
            out.push_back(nullopt);
        if (out.size() > 30000) throw runtime_error("cyclic tree");
    }
    while (!out.empty() && !out.back()) out.pop_back();
    return out;
}
vector<int> listData(ListNode* p) {
    vector<int> out;
    for (; p; p = p->next) {
        out.push_back(p->val);
        if (out.size() > 50000) throw runtime_error("cyclic list");
    }
    return out;
}
int fixtureTarget;
bool isBadVersion(int x) { return x >= fixtureTarget; }
int guess(int x) { return (fixtureTarget > x) - (fixtureTarget < x); }
int rand7() {
    static mt19937 rng(600);
    return uniform_int_distribution<int>(1, 7)(rng);
}
void render(bool b) { cout << (b ? "true" : "false"); }
void render(int v) { cout << v; }
void render(long v) { cout << v; }
void render(long long v) { cout << v; }
void render(unsigned v) { cout << v; }
void render(unsigned long v) { cout << v; }
void render(unsigned long long v) { cout << v; }
void render(double v) { cout << setprecision(17) << v; }
void render(const string& s) {
    cout << '"';
    for (unsigned char ch : s) {
        if (ch == '"' || ch == '\\')
            cout << '\\' << ch;
        else if (ch < 32)
            cout << "\\u" << hex << setw(4) << setfill('0') << int(ch) << dec << setfill(' ');
        else
            cout << ch;
    }
    cout << '"';
}
void render(char c) { render(string(1, c)); }
void render(nullptr_t) { cout << "null"; }
void render(const optional<int>& v) {
    if (v)
        render(*v);
    else
        render(nullptr);
}
void render(TreeNode*);
void render(ListNode*);
void render(const NestedInteger&);
template <class T>
void render(const vector<T>& v) {
    cout << '[';
    bool first = true;
    for (const auto& x : v) {
        if (!first) cout << ',';
        first = false;
        render(x);
    }
    cout << ']';
}
void render(TreeNode* t) { render(treeData(t)); }
void render(ListNode* t) { render(listData(t)); }
void render(const NestedInteger& v) {
    if (v.isInteger())
        render(v.getInteger());
    else
        render(v.getList());
}
template <class T>
void emit(const T& v) {
    render(v);
    cout << '\n';
}
void emitNull() { emit(nullptr); }
