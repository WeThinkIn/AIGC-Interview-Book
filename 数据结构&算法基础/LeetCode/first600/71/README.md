# 71. 简化路径

中等 · 算法 · [原题](https://leetcode.cn/problems/simplify-path/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../70/README.md) · [下一题](../72/README.md)

将绝对路径化为仅保留有效目录名和单个分隔符的规范路径。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/simplify-path/submissions/764035382/) | 265/265 | 0 ms | 100.00% | 19.1 MB | 41.99% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用目录栈消去当前目录与父目录

按斜杠切分，跳过空项和单点。遇到双点时弹出最近的目录，普通名字则入栈。最后用单个斜杠连接各项。

### 为什么成立

扫描完每个片段后，栈就是从根目录到当前目录的有效路径。父目录操作只影响栈顶，空栈时停留在根目录。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

三个点或包含点的目录名都属于普通名称。输出为空时仍应保留根目录斜杠。

### Python 3

```python
class Solution:
    def simplifyPath(self, path: str) -> str:
        stack = []
        for part in path.split("/"):
            if not part or part == ".":
                continue
            if part == "..":
                if stack:
                    stack.pop()
            else:
                stack.append(part)
        return "/" + "/".join(stack)
```

## C++ 与 Java 的实现细节

用栈保存当前绝对路径的分量，只把单点和双点视为特殊目录。根目录收到双点仍留在根。扫描和重建各一次，时间与空间均为 O(n)。

### C++

```cpp
class Solution {
public:
    string simplifyPath(string path) {
        vector<string> parts;
        istringstream input(path);
        string s;
        while (getline(input, s, '/')) {
            if (s.empty() || s == ".") continue;
            if (s == "..") {
                if (!parts.empty()) parts.pop_back();
            } else
                parts.push_back(s);
        }
        string out;
        for (auto& p : parts) {
            out += '/';
            out += p;
        }
        return out.empty() ? "/" : out;
    }
};
```

### Java

```java
class Solution {
    public String simplifyPath(String path) {
        Deque<String> dirs = new ArrayDeque<>();
        for (String d : path.split("/")) {
            if (d.isEmpty() || d.equals("."))
                continue;
            if (d.equals("..")) {
                if (!dirs.isEmpty())
                    dirs.removeLast();
            } else
                dirs.addLast(d);
        }
        return "/" + String.join("/", dirs);
    }
}
```

## 本地复核

Python 3 通过 5 + 100 组、C++ 通过 5 + 9 组、Java 通过 5 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
