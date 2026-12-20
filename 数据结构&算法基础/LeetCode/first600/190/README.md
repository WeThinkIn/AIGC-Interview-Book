# 190. 颠倒二进制位

简单 · 算法 · [原题](https://leetcode.cn/problems/reverse-bits/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../189/README.md) · [下一题](../191/README.md)

把输入整数的三十二位二进制表示逆序，返回对应整数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/reverse-bits/submissions/764039420/) | 600/600 | 0 ms | 100.00% | 19 MB | 81.96% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 定宽二进制串逆序

先按三十二位补齐高位零，再翻转字符串并按二进制解析。

### 为什么成立

位于位置 i 的字符翻转后恰好处在位置 31−i，所有位的权重都按要求交换。

时间复杂度为 `O(1)，固定位宽 32`，辅助空间为 `O(1)，固定位宽 32`。

### 边界条件

直接翻转没有补零的二进制串会丢失低位。若要反复调用，可预先计算每种字节的逆序结果再交换四个字节。

### Python 3

```python
class Solution:
    def reverseBits(self, n):
        return int(f"{n:032b}"[::-1], 2)
```

## C++ 与 Java 的实现细节

按 1、2、4、8、16 位分组逐层互换左右半块。C++ 全程使用无符号右移，Java 调用 Integer.reverse。固定 32 位时用时与空间均为 O(1)。

### C++

```cpp
class Solution {
public:
    int reverseBits(int n) {
        unsigned x = n;
        x = ((x & 0x55555555u) << 1) | ((x >> 1) & 0x55555555u);
        x = ((x & 0x33333333u) << 2) | ((x >> 2) & 0x33333333u);
        x = ((x & 0x0f0f0f0fu) << 4) | ((x >> 4) & 0x0f0f0f0fu);
        x = ((x & 0x00ff00ffu) << 8) | ((x >> 8) & 0x00ff00ffu);
        return (x << 16) | (x >> 16);
    }
};
```

### Java

```java
class Solution {
    public int reverseBits(int n) {
        return Integer.reverse(n);
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
