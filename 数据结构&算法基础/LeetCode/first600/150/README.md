# 150. 逆波兰表达式求值

中等 · 算法 · [原题](https://leetcode.cn/problems/evaluate-reverse-polish-notation/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../149/README.md) · [下一题](../151/README.md)

计算有效逆波兰表达式，除法结果向零截断。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/evaluate-reverse-polish-notation/submissions/764038424/) | 24/24 | 2 ms | 71.91% | 20.3 MB | 79.20% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用操作数栈计算后缀表达式

遇到数字就入栈，遇到运算符就取出两个最近的完整子表达式结果。先弹出的数位于右侧，计算后再将新值入栈。

### 为什么成立

后缀表达式先给出两个操作数再给出运算符，故栈顶两项恰好构成当前运算的两个输入。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

负数直接使用整除会向下取整。先取绝对值整除再恢复符号，可严格实现向零截断。

### Python 3

```python
class Solution:
    def evalRPN(self, tokens):
        stack = []
        for x in tokens:
            if x not in {"+", "-", "*", "/"}:
                stack.append(int(x))
                continue
            b = stack.pop()
            a = stack.pop()
            if x == "+":
                v = a + b
            elif x == "-":
                v = a - b
            elif x == "*":
                v = a * b
            else:
                v = abs(a) // abs(b)
                if (a < 0) != (b < 0):
                    v = -v
            stack.append(v)
        return stack[0]
```

## C++ 与 Java 的实现细节

单个非数字字符才是操作符，负数按完整词元解析。先弹出右操作数，再更新栈顶的左操作数，保持减法和除法次序。时间 O(总字符数)，空间 O(词元数)。

### C++

```cpp
class Solution {
public:
    int evalRPN(vector<string>& tokens) {
        vector<int> stack;
        stack.reserve(tokens.size());
        for (auto& s : tokens) {
            if (s.size() > 1 || isdigit(s[0]))
                stack.push_back(stoi(s));
            else {
                int b = stack.back();
                stack.pop_back();
                int& a = stack.back();
                switch (s[0]) {
                    case '+':
                        a += b;
                        break;
                    case '-':
                        a -= b;
                        break;
                    case '*':
                        a *= b;
                        break;
                    default:
                        a /= b;
                }
            }
        }
        return stack.back();
    }
};
```

### Java

```java
class Solution {
    public int evalRPN(String[] tokens) {
        int[] stack = new int[tokens.length];
        int top = 0;
        for (String s : tokens) {
            if (s.length() > 1 || Character.isDigit(s.charAt(0)))
                stack[top++] = Integer.parseInt(s);
            else {
                int b = stack[--top];
                switch (s.charAt(0)) {
                    case '+':
                        stack[top - 1] += b;
                        break;
                    case '-':
                        stack[top - 1] -= b;
                        break;
                    case '*':
                        stack[top - 1] *= b;
                        break;
                    default:
                        stack[top - 1] /= b;
                }
            }
        }
        return stack[0];
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
