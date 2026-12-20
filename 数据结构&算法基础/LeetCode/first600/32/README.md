# 32. 最长有效括号

困难 · 算法 · [原题](https://leetcode.cn/problems/longest-valid-parentheses/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../31/README.md) · [下一题](../33/README.md)

求只含圆括号的字符串中最长合法连续子串长度。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/longest-valid-parentheses/submissions/764030823/) | 237/237 | 21 ms | 9.05% | 19.1 MB | 89.45% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/longest-valid-parentheses/submissions/764031563/) | 237/237 | 10 ms | 78.35% | 20.1 MB | 63.16% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/longest-valid-parentheses/submissions/764168237/) | 237/237 | 1 ms | 62.46% | 10.1 MB | 96.77% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/longest-valid-parentheses/submissions/764168291/) | 237/237 | 3 ms | 55.84% | 44.2 MB | 91.17% |

</div>

## 从两个方向消除不匹配括号

从左向右统计左右括号数，右括号超出时重置，相等时更新答案。再从右向左对称扫描，左括号超出时重置。

### 为什么成立

正向扫描遇到无法匹配的右括号时，跨过该位置的当前候选不可能有效。若一个合法片段被前面多余的左括号遮住，反向扫描会在这些左括号之前识别平衡段。两个方向合起来覆盖被多余括号分隔的最长有效区间。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

只正向扫描会漏掉 (() 后面的两个字符。遇到计数相等时不要清零，紧邻的合法段还能合并。

### Python 3 · 基础解

```python
class Solution:
    def longestValidParentheses(self, s: str):
        best = left = right = 0
        for ch in s:
            if ch == "(":
                left += 1
            else:
                right += 1
            if left == right:
                best = max(best, left * 2)
            elif right > left:
                left = right = 0
        left = right = 0
        for ch in reversed(s):
            if ch == "(":
                left += 1
            else:
                right += 1
            if left == right:
                best = max(best, left * 2)
            elif left > right:
                left = right = 0
        return best
```

## 用未配对下标直接量出合法后缀

将最近一次无法匹配的右括号下标放在栈底，起初为负一。栈中其余位置存放待匹配的左括号。配对成功就弹出栈顶，用当前下标减去新的栈顶下标。

成功配对时，新栈顶之后到当前位置的括号都已成对。若向左多取一个字符就会包含尚未匹配的括号，因此测得的是以这里结尾的最长合法后缀。

时间为 O(n)，辅助空间为 O(n)。只需一趟扫描，遇到长串左括号时会使用线性空间。若更在意辅助空间，可选主实现的双向计数。

### Python 3 · 对照解

```python
class Solution:
    def longestValidParentheses(self, s):
        unmatched = [-1]
        best = 0
        for i, c in enumerate(s):
            if c == "(":
                unmatched.append(i)
            elif len(unmatched) == 1:
                unmatched[0] = i
            else:
                unmatched.pop()
                length = i - unmatched[-1]
                if length > best:
                    best = length
        return best
```

## C++ 与 Java 的实现细节

从左向右扫描时，右括号过多会截断所有跨越此处的合法片段。反向再扫一次补齐左括号过多遮挡的情况。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int longestValidParentheses(string s) {
        int best = 0, left = 0, right = 0;
        for (auto c : s) {
            if (c == '(')
                left++;
            else
                right++;
            if (left == right)
                best = max(best, 2 * left);
            else if (right > left)
                left = right = 0;
        }
        left = right = 0;
        for (int i = int(s.size()) - 1; i >= 0; i--) {
            if (s[i] == '(')
                left++;
            else
                right++;
            if (left == right)
                best = max(best, 2 * left);
            else if (left > right)
                left = right = 0;
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int longestValidParentheses(String s) {
        int best = 0, left = 0, right = 0;
        for (int i = 0; i < s.length(); i++) {
            if (s.charAt(i) == '(')
                left++;
            else
                right++;
            if (left == right)
                best = Math.max(best, 2 * left);
            else if (right > left)
                left = right = 0;
        }
        left = right = 0;
        for (int i = s.length() - 1; i >= 0; i--) {
            if (s.charAt(i) == '(')
                left++;
            else
                right++;
            if (left == right)
                best = Math.max(best, 2 * left);
            else if (left > right)
                left = right = 0;
        }
        return best;
    }
}
```

## 本地复核

基础解 通过 3 + 45 组、对照解 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
