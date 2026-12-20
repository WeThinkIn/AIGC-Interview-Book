# 171. Excel 表列序号

简单 · 算法 · [原题](https://leetcode.cn/problems/excel-sheet-column-number/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../170/README.md) · [下一题](../172/README.md)

将由大写字母构成的表格列名还原为正整数列号。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/excel-sheet-column-number/submissions/764038972/) | 1002/1002 | 1 ms | 22.57% | 19.1 MB | 32.96% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/excel-sheet-column-number/submissions/764041930/) | 1002/1002 | 0 ms | 100.00% | 19.2 MB | 10.38% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从左向右累加列名的位权

每读取一个字母，前缀值乘以 26，再加上当前字母在字母表中的一基编号。

### 为什么成立

已读前缀增加一位时，每个原有字母的位权都放大 26 倍。新添的个位贡献就是该字母编号。

时间复杂度为 `O(L)，L 为列名长度`，辅助空间为 `O(1)`。

### 边界条件

A 代表 1，Z 代表 26，所以 AA 对应 27。

### Python 3 · 基础解

```python
class Solution:
    def titleToNumber(self, columnTitle):
        ans = 0
        for c in columnTitle:
            ans = ans * 26 + ord(c) - 64
        return ans
```

## 按 ASCII 字节累积列号

先把列名转为 ASCII 字节序列，遍历时直接得到整数，减去 64 就是当前位的值。

已读前缀的每个位权在追加字符后都扩大 26 倍，再加上新字母对应的 1 到 26，归纳可得完整列号。

时间为 O(n)，辅助空间为 O(n)。Z 对应 26，不能按普通的零起点数位处理。编码会分配一份字节副本。

### Python 3 · 对照解

```python
class Solution:
    def titleToNumber(self, columnTitle):
        ans = 0
        for value in columnTitle.encode("ascii"):
            ans = 26 * ans + (value - 64)
        return ans
```

## C++ 与 Java 的实现细节

依次将旧列号乘 26，再加当前字母从一开始的序号。整个转换按高位到低位完成，时间 O(L)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int titleToNumber(string columnTitle) {
        int value = 0;
        for (char c : columnTitle) value = 26 * value + (c - 'A' + 1);
        return value;
    }
};
```

### Java

```java
class Solution {
    public int titleToNumber(String columnTitle) {
        int value = 0;
        for (int i = 0; i < columnTitle.length(); i++)
            value = 26 * value + (columnTitle.charAt(i) - 'A' + 1);
        return value;
    }
}
```

## 本地复核

基础解 通过 3 + 100 组、对照解 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
