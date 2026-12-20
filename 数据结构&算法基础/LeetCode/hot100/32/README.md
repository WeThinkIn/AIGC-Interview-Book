# 32. 最长有效括号

Hot 100 · 第 90 题 · 动态规划

困难 · 算法 · [原题](https://leetcode.cn/problems/longest-valid-parentheses/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../416/README.md) · [下一题](../62/README.md)

求字符串中最长合法括号子串的长度。

**数据范围与要求**　输入只含左右圆括号，允许空串，最长 30,000 个字符。答案按连续子串的字符数计算，不按括号对数计算。

Python 3 本次推荐[第三解](variant.py)。与内存击败率最高的版本相比，时间击败率高 69.47 个百分点，内存击败率低 9.16 个百分点。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[第三解](extended.cpp)。与内存击败率最高的版本相比，时间击败率高 37.54 个百分点，内存击败率低 8.14 个百分点。若优先内存，可看[基础解](solution.cpp)。

Java 本次推荐[第三解](Extended.java)。与内存击败率最高的版本相比，时间击败率高 44.09 个百分点，内存击败率低 22.10 个百分点。若优先内存，可看[基础解](Solution.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/longest-valid-parentheses/submissions/764030823/) | 237/237 | 21 ms | 9.05% | 19.1 MB | 89.45% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/longest-valid-parentheses/submissions/764031563/) | 237/237 | 10 ms | 78.35% | 20.1 MB | 63.16% |
| [Python 3 · 第三解](variant.py) | [官网通过](https://leetcode.cn/problems/longest-valid-parentheses/submissions/764186952/) | 237/237 | 10 ms | 78.52% | 19.2 MB | 80.29% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/longest-valid-parentheses/submissions/764168237/) | 237/237 | 1 ms | 62.46% | 10.1 MB | 96.77% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/longest-valid-parentheses/submissions/764230596/) | 237/237 | 6 ms | 14.86% | 12.1 MB | 16.73% |
| [C++ · 第三解](extended.cpp) | [官网通过](https://leetcode.cn/problems/longest-valid-parentheses/submissions/764237851/) | 237/237 | 0 ms | 100.00% | 11.4 MB | 88.63% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/longest-valid-parentheses/submissions/764168291/) | 237/237 | 3 ms | 55.84% | 44.2 MB | 91.17% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/longest-valid-parentheses/submissions/764230650/) | 237/237 | 2 ms | 86.87% | 45.8 MB | 45.29% |
| [Java · 第三解](Extended.java) | [官网通过](https://leetcode.cn/problems/longest-valid-parentheses/submissions/764237877/) | 237/237 | 1 ms | 99.93% | 44.8 MB | 69.08% |

</div>

## 从两个方向消除不匹配括号

从左向右统计左右括号数，右括号超出时重置，相等时更新答案。再从右向左对称扫描，左括号超出时重置。

### 手推一例

输入为 `s = ")()())()"`。

输出 `4`。

首个右括号使起始边界落在下标 0。随后两组括号连续配对，到下标 4 已得到长度 4。下标 5 的右括号无法匹配，末尾的括号只能另起一段。

### 为什么成立

正向扫描遇到无法匹配的右括号时，跨过该位置的当前候选不可能有效。若一个合法片段被前面多余的左括号遮住，反向扫描会在这些左括号之前识别平衡段。两个方向合起来覆盖被多余括号分隔的最长有效区间。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

只正向扫描会漏掉 (() 后面的两个字符。遇到计数相等时不要清零，紧邻的合法段还能合并。

### 如何选解法

栈能记录上一个断点和仍未匹配的左括号下标。动态规划适合解释一段有效后缀怎样接到更早的一段上。若只要长度且空间受限，可从左到右、再从右到左各扫一遍，用两个计数器覆盖两种失衡方向。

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

## Python 3 · 在每个右括号处回溯前一段长度

dp[i] 表示前 i 个字符中以最后一位结束的最长合法长度。若当前是右括号，就跳过紧邻的整段合法括号，检查更早的一位是否为左括号。配对成功时，再接上这个左括号前的合法段。时间 O(n)，辅助空间 O(n)。

### Python 3 · 第三解

```python
class Solution:
    def longestValidParentheses(self, s: str):
        dp = [0] * (len(s) + 1)
        best = 0
        for i, c in enumerate(s):
            if c == ")":
                j = i - dp[i] - 1
                if j >= 0 and s[j] == "(":
                    value = dp[i] + 2 + dp[j]
                    dp[i + 1] = value
                    if value > best:
                        best = value
        return best
```

## C++ 与 Java 的实现细节

从左向右扫描时，右括号过多会截断所有跨越此处的合法片段。反向再扫一次补齐左括号过多遮挡的情况。时间 O(n)，空间 O(1)。

### C++ · 基础解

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

## C++ · 单次扫描，记录仍未配对的位置

栈底保存最近一个无法匹配的右括号下标，初始为 −1。遇到左括号压入下标。遇到右括号就弹出最近左括号，用当前下标减去新栈顶得到最长合法后缀长度。若没有可配对的左括号，直接更新栈底。时间 O(n)，辅助空间 O(n)。

### C++ · 对照解

```cpp
class Solution {
public:
    int longestValidParentheses(string s) {
        int n = s.size();
        vector<int> positions(n + 1);
        int top = 0, answer = 0;
        positions[0] = -1;
        for (int i = 0; i < n; i++) {
            if (s[i] == '(')
                positions[++top] = i;
            else if (top == 0)
                positions[0] = i;
            else {
                int length = i - positions[--top];
                if (length > answer) answer = length;
            }
        }
        return answer;
    }
};
```

## C++ · 用短整数保存每个结尾的最长合法长度

用 dp[i] 记录前 i 个字符中恰好在第 i 个字符结束的最长合法段长。如果当前是右括号，跳过前一项已经匹配的整段，检查再往前一个字符是否是左括号。若匹配，就把更早的合法后缀也接上。题面总长不超过 30000，数组元素用 unsigned short 即可。时间 O(n)，辅助空间 O(n)。只求长度且额外存储受限时，可以选两遍计数法。

### C++ · 第三解

```cpp
class Solution {
public:
    int longestValidParentheses(string s) {
        vector<unsigned short> dp(s.size() + 1);
        int best = 0;
        for (int i = 1; i < s.size(); ++i) {
            if (s[i] == '(') continue;
            int match = i - dp[i] - 1;
            if (match >= 0 && s[match] == '(') {
                int len = dp[match] + dp[i] + 2;
                dp[i + 1] = len;
                best = max(best, len);
            }
        }
        return best;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 单次扫描，记录仍未配对的位置

栈底保存最近一个无法匹配的右括号下标，初始为 −1。遇到左括号压入下标。遇到右括号就弹出最近左括号，用当前下标减去新栈顶得到最长合法后缀长度。若没有可配对的左括号，直接更新栈底。时间 O(n)，辅助空间 O(n)。

### Java · 对照解

```java
class Solution {
    public int longestValidParentheses(String s) {
        int n = s.length();
        int[] positions = new int[n + 1];
        int top = 0, answer = 0;
        positions[0] = -1;
        for (int i = 0; i < n; i++) {
            if (s.charAt(i) == '(')
                positions[++top] = i;
            else if (top == 0)
                positions[0] = i;
            else {
                int length = i - positions[--top];
                if (length > answer) answer = length;
            }
        }
        return answer;
    }
}
```

## Java · 跳过已配对的后缀，找到可以连接的左括号

令 dp[i] 表示前 i 个字符中以最后一位结束的最长合法后缀长度。新字符为右括号时，跳过此前的合法后缀，检查更前面的一位能否与它配对。若能，就把这对括号、内部的合法串以及左括号之前的合法后缀连在一起。长度不会超过 30000，short 数组足以存放。时间 O(n)，空间 O(n)。若放宽长度上限，应改用 int 数组。

### Java · 第三解

```java
class Solution {
    public int longestValidParentheses(String s) {
        int n = s.length(), best = 0;
        short[] dp = new short[n + 1];
        for (int i = 1; i < n; i++) {
            if (s.charAt(i) != ')') continue;
            int left = i - dp[i] - 1;
            if (left >= 0 && s.charAt(left) == '(') {
                int length = dp[left] + dp[i] + 2;
                dp[i + 1] = (short) length;
                if (length > best) best = length;
            }
        }
        return best;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、Python 3 · 第三解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、C++ · 第三解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组、Java · 第三解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 16,382 组输入用于[专项测试](../check_small.py)。在 Hot 100 目录运行 `python3 -B check_small.py --only 32` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
