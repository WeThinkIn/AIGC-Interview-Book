# 591. 标签验证器

困难 · 算法 · [原题](https://leetcode.cn/problems/tag-validator/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../590/README.md) · [下一题](../592/README.md)

判断代码是否由唯一的合法根标签包围，并满足标签嵌套和 CDATA 规则。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比相同，内存击败百分比更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/tag-validator/submissions/764148822/) | 261/261 | 1 ms | 30.00% | 19.3 MB | 36.67% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/tag-validator/submissions/764161918/) | 261/261 | 1 ms | 30.00% | 19.1 MB | 56.67% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 显式标签栈与 CDATA 整段跳过

扫描每个小于号，优先识别 CDATA 并跳至第一个结束标记，否则解析长度一到九的全大写起止标签。栈记录还未闭合的标签。

### 为什么成立

普通内容只能出现在标签内，闭标签必须匹配栈顶。根标签一旦闭合就不能再有任何字符，扫描到末尾时栈空才能保证所有开始标签已经配对。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

CDATA 不能在根外出现，其内部的尖括号不参与标签配对。普通文本中的孤立小于号必须判为无效。

### Python 3 · 基础解

```python
class Solution:
    def isValid(self, code):
        stack = []
        i = 0
        while i < len(code):
            if i and not stack:
                return False
            if code.startswith("<![CDATA[", i):
                if not stack:
                    return False
                end = code.find("]]>", i + 9)
                if end < 0:
                    return False
                i = end + 3
            elif code[i] == "<":
                closing = code.startswith("</", i)
                start = i + 1 + closing
                end = code.find(">", start, start + 10)
                if end <= start:
                    return False
                name = code[start:end]
                if not all("A" <= c <= "Z" for c in name):
                    return False
                if closing:
                    if not stack or stack.pop() != name:
                        return False
                else:
                    stack.append(name)
                i = end + 1
            elif not stack:
                return False
            else:
                i += 1
        return i > 0 and not stack
```

## 批量越过普通文本，只在标签边界解析

用限定长度的正则检查开始或结束标签，进入标签内部后直接查找下一处小于号。CDATA 块则一直跳到第一个合法结束符。

标签外不能出现独立文本，栈空后必须恰好读完整串。标签内普通文本没有小于号，可整段跳过。闭合时核对栈顶保证嵌套顺序唯一。

时间为 O(n)，辅助空间为 O(h)，h 为嵌套深度。根标签前后都不能附加内容。未闭合的 CDATA、超过九位的标签名和小写字母都会失败。

### Python 3 · 对照解

```python
import re


class Solution:
    def isValid(self, code):
        if not code.startswith("<") or not code.endswith(">"):
            return False
        stack = []
        i = 0
        tag = re.compile(r"<(/?)([A-Z]{1,9})>")
        while i < len(code):
            if code.startswith("<![CDATA[", i):
                if not stack:
                    return False
                end = code.find("]]>", i + 9)
                if end < 0:
                    return False
                i = end + 3
            else:
                m = tag.match(code, i)
                if m is None:
                    return False
                close, name = m.groups()
                if close:
                    if not stack or stack.pop() != name:
                        return False
                else:
                    stack.append(name)
                i = m.end()
            if not stack:
                return i == len(code)
            i = code.find("<", i)
            if i < 0:
                return False
        return False
```

## C++ 与 Java 的实现细节

栈里只放尚未闭合的标签名。首个根标签关闭后不再允许额外内容，CDATA 只能出现在打开的标签内部，匹配到结束标记之前跳过全部原文。标签名称逐字检查长度与大写范围。时间 O(n)，空间 O(嵌套深度)。

### C++

```cpp
class Solution {
public:
    bool isValid(string code) {
        vector<string_view> stack;
        string_view s = code;
        int i = 0, n = s.size();
        if (!n) return false;
        while (i < n) {
            if (i > 0 && stack.empty()) return false;
            if (s[i] != '<') {
                if (stack.empty()) return false;
                i++;
                continue;
            }
            if (s.substr(i, 9) == "<![CDATA[") {
                if (stack.empty()) return false;
                auto end = s.find("]]>", i + 9);
                if (end == string_view::npos) return false;
                i = end + 3;
                continue;
            }
            i++;
            bool close = i < n && s[i] == '/';
            if (close) i++;
            int start = i;
            while (i < n && s[i] >= 'A' && s[i] <= 'Z')
                ++i;
            if (i == n || s[i] != '>' || i == start || i - start > 9) return false;
            auto name = s.substr(start, i - start);
            if (close) {
                if (stack.empty() || stack.back() != name) return false;
                stack.pop_back();
            } else
                stack.push_back(name);
            i++;
        }
        return stack.empty();
    }
};
```

### Java

```java
class Solution {
    public boolean isValid(String code) {
        Deque<String> st = new ArrayDeque<>();
        int i = 0, n = code.length();
        if (n == 0) return false;
        while (i < n) {
            if (i > 0 && st.isEmpty()) return false;
            if (code.charAt(i) != '<') {
                if (st.isEmpty()) return false;
                i++;
                continue;
            }
            if (code.startsWith("<![CDATA[", i)) {
                if (st.isEmpty()) return false;
                int end = code.indexOf("]]>", i + 9);
                if (end < 0) return false;
                i = end + 3;
                continue;
            }
            i++;
            boolean close = i < n && code.charAt(i) == '/';
            if (close) i++;
            int start = i;
            while (i < n && code.charAt(i) >= 'A' && code.charAt(i) <= 'Z')
                ++i;
            if (i == n || code.charAt(i) != '>' || i == start || i - start > 9) return false;
            String tag = code.substring(start, i);
            if (close) {
                if (st.isEmpty() || !st.pop().equals(tag)) return false;
            } else
                st.push(tag);
            i++;
        }
        return st.isEmpty();
    }
}
```

## 本地复核

基础解 通过 3 + 98 组、对照解 通过 3 + 98 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
