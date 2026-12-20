# 388. 文件的最长绝对路径

中等 · 算法 · [原题](https://leetcode.cn/problems/longest-absolute-file-path/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../387/README.md) · [下一题](../389/README.md)

从带制表符缩进的文件系统描述中，求最长文件绝对路径的长度。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/longest-absolute-file-path/submissions/764047097/) | 26/26 | 0 ms | 100.00% | 19.1 MB | 31.73% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 只保存每层目录前缀的长度

行首的制表符数就是所在深度。查表取出父目录前缀长度，加上文件名长度。如果当前是目录，更新下一层前缀并预留斜杠。

### 为什么成立

同一深度最近一次出现的目录是接下来该目录内部条目的父目录。进入新目录会覆盖相应层的长度，更深的旧长度只会在被重写后使用。

时间复杂度为 `O(n)`，辅助空间为 `O(n) 含分行，目录长度表 O(h)`。

### 边界条件

文件路径末尾没有分隔符。不要用 strip 删除名字中的空格，全是目录时返回零。

### Python 3

```python
class Solution:
    def lengthLongestPath(self, input):
        prefix = [0]
        best = 0
        for line in input.split("\n"):
            name = line.lstrip("\t")
            depth = len(line) - len(name)
            length = prefix[depth] + len(name)
            if "." in name:
                best = max(best, length)
            elif len(prefix) == depth + 1:
                prefix.append(length + 1)
            else:
                prefix[depth + 1] = length + 1
        return best
```

## C++ 与 Java 的实现细节

按行扫描开头的制表符得到深度，对目录保存包含末尾斜线的累计长度，对文件只更新答案。每个字符恰读一次，无须创建路径字符串。时间和空间 O(n)。

### C++

```cpp
class Solution {
public:
    int lengthLongestPath(string input) {
        int n = input.size(), best = 0;
        vector<int> prefix(n + 2);
        for (int i = 0; i < n;) {
            int depth = 0;
            while (i < n && input[i] == '\t') {
                depth++;
                i++;
            }
            int start = i;
            bool file = false;
            while (i < n && input[i] != '\n') {
                if (input[i] == '.') file = true;
                i++;
            }
            int len = prefix[depth] + i - start;
            if (file)
                best = max(best, len);
            else
                prefix[depth + 1] = len + 1;
            i++;
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int lengthLongestPath(String input) {
        int n = input.length(), best = 0;
        int[] prefix = new int[n + 2];
        for (int i = 0; i < n;) {
            int depth = 0;
            while (i < n && input.charAt(i) == '\t') {
                depth++;
                i++;
            }
            int start = i;
            boolean file = false;
            while (i < n && input.charAt(i) != '\n') {
                if (input.charAt(i) == '.') file = true;
                i++;
            }
            int len = prefix[depth] + i - start;
            if (file)
                best = Math.max(best, len);
            else
                prefix[depth + 1] = len + 1;
            i++;
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 3 + 46 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
