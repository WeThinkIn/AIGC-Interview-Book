# 20. 有效的括号

Hot 100 · 第 69 题 · 栈

简单 · 算法 · [原题](https://leetcode.cn/problems/valid-parentheses/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../4/README.md) · [下一题](../155/README.md)

判断一串括号能否按类型正确配对，且没有交叉或落单的括号。

**数据范围与要求**　字符串长度为 1 到 10,000，只含圆括号、方括号和花括号。闭合时类型和嵌套次序都要匹配。

Python 3 本次推荐[对照解](alternative.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。表中同为 99.78% 的内存击败率，展开后为基础解 99.7823%、对照解 99.7753%。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/valid-parentheses/submissions/764025724/) | 103/103 | 0 ms | 100.00% | 19 MB | 78.97% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/valid-parentheses/submissions/764026327/) | 103/103 | 0 ms | 100.00% | 19 MB | 83.63% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/valid-parentheses/submissions/764165640/) | 103/103 | 0 ms | 100.00% | 8.4 MB | 99.78% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/valid-parentheses/submissions/764228037/) | 103/103 | 1 ms | 24.05% | 8.4 MB | 99.78% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/valid-parentheses/submissions/764165700/) | 103/103 | 1 ms | 99.85% | 42.2 MB | 99.47% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/valid-parentheses/submissions/764228089/) | 103/103 | 4 ms | 49.30% | 42.6 MB | 70.67% |

</div>

## 栈顶记录下一个应出现的右括号

合法串中的括号总是成对出现，长度为奇数时可以直接返回 False。长度为偶数时从左往右扫描。遇到左括号，把与它配对的右括号压栈。读到右括号时，它必须等于栈顶，匹配后再继续。最后检查栈是否为空。

读到 ([)] 的前两个字符后，栈从底到顶是 ) 和 ]。第三个字符为 )，不能跳过 ] 去和栈底配对，否则两对括号会交叉。

### 手推一例

输入为 `s = "([)]"`。

输出 `false`。

读完前两个字符后，最先需要闭合的是方括号。遇到右圆括号时，栈顶类型不匹配，立即失败。左右括号总数相等仍然可能非法。

### 为什么成立

读完一个仍可能合法的前缀时，栈从顶到底正好是结束当前各层嵌套所需的闭合顺序。新开一层必须最先闭合，正好对应压栈。空栈收到右括号、闭合顺序不符，都无法由后缀修复。扫描完毕时，空栈表示所有层都已闭合。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

最坏情况下每个字符入栈一次，或者出栈一次。偶数个左括号连续出现时栈长可达输入长度。奇数长度分支只查看字符串长度，所需时间和空间都是常数。

### 边界条件

左右括号数量相同仍可能非法，例如 )( 和 ([)]。本地遍历六种符号组成的所有 1 至 6 位串，用反复消去相邻匹配对的方法核对结果。

### 如何选解法

任意时刻只需核对最近一个尚未闭合的括号。可以在遇到左括号时直接压入期望的右括号，读到右括号便只需一次比较。栈空间由最大嵌套深度决定，连续 n 个左括号会占用 O(n) 空间。

### Python 3 · 基础解

```python
class Solution:
    def isValid(self, s: str) -> bool:
        if len(s) & 1:
            return False
        closing = {'(': ')', '[': ']', '{': '}'}
        expected = []
        for char in s:
            if char in closing:
                expected.append(closing[char])
            elif not expected or expected.pop() != char:
                return False
        return not expected
```

## 把实际读到的左括号保存在栈中

右括号出现时查表，得到应当匹配的左括号，与栈顶比较。这种写法便于在报错时保留未闭合左括号的信息。每个括号只处理一次，时间 O(n)，最坏辅助空间 O(n)。

### Python 3 · 对照解

```python
class Solution:
    def isValid(self, s: str) -> bool:
        pairs = {')': '(', ']': '[', '}': '{'}
        stack = []
        for char in s:
            opening = pairs.get(char)
            if opening is None:
                stack.append(char)
            elif not stack or stack.pop() != opening:
                return False
        return not stack
```

## C++ 与 Java 的实现细节

栈里存期待的右括号，读到闭括号时只比较栈顶。C++ 复用按值传入的字符串前缀，Java 用字符数组。时间 O(n)，计入输入副本或数组的空间 O(n)。

### C++ · 基础解

```cpp
class Solution {
public:
    bool isValid(string s) {
        if (s.size() % 2) return false;
        int top = 0;
        for (char c : s) {
            if (c == '(' || c == '[' || c == '{')
                s[top++] = c == '(' ? ')' : c == '[' ? ']' : '}';
            else if (!top || s[--top] != c)
                return false;
        }
        return top == 0;
    }
};
```

## C++ · 按类型匹配最近未闭合的左括号

遇到左括号就入栈，右括号必须与栈顶类型一致。如果剩余字符数已经不足以闭合栈中的左括号，可以立即退出。时间 O(n)，辅助空间 O(n)，实际栈深不超过最大嵌套层数。

### C++ · 对照解

```cpp
class Solution {
public:
    bool isValid(string s) {
        if (s.size() % 2) return false;
        vector<char> open;
        for (int i = 0; i < s.size(); i++) {
            char c = s[i];
            if (c == '(' || c == '[' || c == '{')
                open.push_back(c);
            else {
                char expected = c == ')' ? '(' : c == ']' ? '[' : '{';
                if (open.empty() || open.back() != expected) return false;
                open.pop_back();
            }
            if (open.size() > s.size() - i - 1) return false;
        }
        return open.empty();
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public boolean isValid(String s) {
        if (s.length() % 2 != 0)
            return false;
        char[] stack = new char[s.length() / 2 + 1];
        int top = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '(' || c == '[' || c == '{') {
                if (top >= s.length() - i)
                    return false;
                stack[top++] = c == '(' ? ')' : c == '[' ? ']' : '}';
            } else if (top == 0 || stack[--top] != c)
                return false;
        }
        return top == 0;
    }
}
```

## Java · 按类型匹配最近未闭合的左括号

遇到左括号就入栈，右括号必须与栈顶类型一致。如果剩余字符数已经不足以闭合栈中的左括号，可以立即退出。时间 O(n)，辅助空间 O(n)，实际栈深不超过最大嵌套层数。

### Java · 对照解

```java
class Solution {
    public boolean isValid(String s) {
        int n = s.length();
        if (n % 2 != 0) return false;
        Deque<Character> open = new ArrayDeque<>();
        for (int i = 0; i < n; ++i) {
            char c = s.charAt(i);
            if (c == '(' || c == '[' || c == '{')
                open.push(c);
            else {
                char expected = c == ')' ? '(' : c == ']' ? '[' : '{';
                if (open.isEmpty() || open.pop() != expected) return false;
            }
            if (open.size() > n - i - 1) return false;
        }
        return open.isEmpty();
    }
}
```

## 本地复核

Python 3 · 基础解 通过 5 + 45 组、Python 3 · 对照解 通过 5 + 45 组、C++ · 基础解 通过 5 + 11 组、C++ · 对照解 通过 5 + 11 组、Java · 基础解 通过 5 + 11 组、Java · 对照解 通过 5 + 11 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 9,330 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 20` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
