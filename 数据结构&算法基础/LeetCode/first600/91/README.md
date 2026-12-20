# 91. 解码方法

中等 · 算法 · [原题](https://leetcode.cn/problems/decode-ways/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../90/README.md) · [下一题](../92/README.md)

将数字串切成 1 至 26 对应的编码，求合法切分方式总数。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比相同，内存击败百分比更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/decode-ways/submissions/764036054/) | 269/269 | 1 ms | 44.32% | 19.2 MB | 35.92% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/decode-ways/submissions/764041346/) | 269/269 | 1 ms | 44.32% | 19 MB | 89.72% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按末尾消耗一位或两位分类

用两个变量保存前一位和前两位结束时的切分数。末位非零即可单独解码，末两位组成 10 至 26 时还可以合并解码。

### 为什么成立

每个合法切分的最后一段长度只能为 1 或 2。分别移去它后得到的前缀恰好对应两个旧状态，两类方案互不重叠。

时间复杂度为 `O(n)`，辅助空间为 `O(1) 个整数`。

### 边界条件

0 无法单独解码，但 10 和 20 合法。06 有前导零，不能作为 6 处理。

### Python 3 · 基础解

```python
class Solution:
    def numDecodings(self, s: str) -> int:
        two, one = 1, int(s[0] != "0")
        for i in range(1, len(s)):
            current = one if s[i] != "0" else 0
            if s[i - 1] == "1" or (s[i - 1] == "2" and s[i] <= "6"):
                current += two
            two, one = one, current
        return one
```

## 流式计数并提前终止

从左到右保留上一个字符和两个相邻前缀的计数，分别尝试用一位和两位结束当前前缀。若计数归零立即退出。

第一次归零时，前一前缀仍有合法拆法，因此当前字符只能是零，并且不能与前一个字符配对。零也不能开启下一组，后续再长都无法恢复。

时间为 O(n)，辅助空间为 O(1)。用空前缀的一种拆法初始化。10 和 20 只允许整体解码。

### Python 3 · 对照解

```python
class Solution:
    def numDecodings(self, s):
        previous = ""
        older, ways = 0, 1
        for c in s:
            single = ways if c != "0" else 0
            if previous == "1" or (previous == "2" and c <= "6"):
                single += older
            if not single:
                return 0
            older, ways, previous = ways, single, c
        return ways
```

## C++ 与 Java 的实现细节

最后一位非零时可单独解码，末两位组成 10 到 26 时再加上前两位之前的方案数。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int numDecodings(string s) {
        unsigned a = 1, b = 1;
        for (int i = 0; i < s.size(); i++) {
            unsigned ways = s[i] == '0' ? 0 : b;
            if (i > 0 && (s[i - 1] == '1' || (s[i - 1] == '2' && s[i] <= '6'))) ways += a;
            a = b;
            b = ways;
        }
        return b;
    }
};
```

### Java

```java
class Solution {
    public int numDecodings(String s) {
        int a = 1, b = 1;
        for (int i = 0; i < s.length(); i++) {
            int ways = s.charAt(i) == '0' ? 0 : b;
            if (i > 0
                && (s.charAt(i - 1) == '1' || (s.charAt(i - 1) == '2' && s.charAt(i) <= '6')))
                ways += a;
            a = b;
            b = ways;
        }
        return b;
    }
}
```

## 本地复核

基础解 通过 3 + 110 组、对照解 通过 3 + 110 组、C++ 通过 3 + 12 组、Java 通过 3 + 12 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
