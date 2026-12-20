# 28. 找出字符串中第一个匹配项的下标

简单 · 算法 · [原题](https://leetcode.cn/problems/find-the-index-of-the-first-occurrence-in-a-string/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../27/README.md) · [下一题](../29/README.md)

求模式串在文本中首次出现的起点，找不到时返回 −1。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/find-the-index-of-the-first-occurrence-in-a-string/submissions/764033630/) | 88/88 | 0 ms | 100.00% | 19 MB | 90.28% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用字符串查找返回最左匹配

Python 的 str.find 直接实现最左匹配语义，避免在解释器中逐字符循环和为每个起点创建切片。n 是文本长度，m 是模式长度。

### 为什么成立

判断字符串相等时必须比较连续的 m 个字符。find 返回满足条件的最小下标，没有匹配时返回 −1。复杂度依赖具体解释器实现，CPython 会按输入规模选择查找策略。

时间复杂度为 `CPython 3.11 下最坏 O(n+m)`，辅助空间为 `CPython 查找过程 O(1) 额外空间`。

### 边界条件

index 在未找到时会抛异常。若面试要求自行实现，可以用 KMP 的前缀函数回退，在 O(n+m) 时间和 O(m) 空间内求解。

### Python 3

```python
class Solution:
    def strStr(self, haystack: str, needle: str) -> int:
        return haystack.find(needle)
```

## C++ 与 Java 的实现细节

使用标准库的首次子串定位接口。C++ 未命中时把 npos 显式转换为题目要求的 −1。具体优化由运行库决定，朴素比较的保守时间上界 O(mn)。

### C++

```cpp
class Solution {
public:
    int strStr(string haystack, string needle) {
        auto pos = haystack.find(needle);
        return pos == string::npos ? -1 : int(pos);
    }
};
```

### Java

```java
class Solution {
    public int strStr(String haystack, String needle) {
        return haystack.indexOf(needle);
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
