# 157. 用 Read4 读取 N 个字符

简单 · 算法 · [原题](https://leetcode.cn/problems/read-n-characters-given-read4/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../156/README.md) · [下一题](../158/README.md)

使用一次最多读四个字符的接口，向给定缓冲区写入至多 n 个字符。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0100-0199/0157.Read%20N%20Characters%20Given%20Read4/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 每次最多复制尚缺的字符数

开一个固定四格的临时缓冲区，每次取返回长度和剩余需求中的较小值，再把这部分复制到调用者缓冲区。

### 为什么成立

每次追加的都是文件尚未输出的下一段，累计长度既不会越过需求，也不会超过真实读到的字符数。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

本题只调用一次，最后一批的多余字符无须保留。read4 由调用环境提供。

### Python 3

```python
class Solution:
    def read(self, buf, n):
        block = [""] * 4
        written = 0
        while written < n:
            size = read4(block)
            take = min(size, n - written)
            buf[written : written + take] = block[:take]
            written += take
            if size < 4:
                break
        return written
```

## C++ 与 Java 的实现细节

单次调用时用四字符临时缓冲区，最后一组只复制仍需的字符，避免越过调用者缓冲区。读取 n 个字符用时 O(n)，固定缓冲区占 O(1) 空间。

### C++

```cpp
class Solution {
    char cache[4];
    int start = 0, end = 0;

public:
    int read(char* buf, int n) {
        int copied = 0;
        while (copied < n) {
            if (start == end) {
                end = read4(cache);
                start = 0;
                if (!end) break;
            }
            int take = min(end - start, n - copied);
            copy_n(cache + start, take, buf + copied);
            copied += take;
            start += take;
        }
        return copied;
    }
};
```

### Java

```java
public class Solution extends Reader4 {
    private final char[] cache = new char[4];
    private int start, end;
    public int read(char[] buf, int n) {
        int copied = 0;
        while (copied < n) {
            if (start == end) {
                end = read4(cache);
                start = 0;
                if (end == 0) break;
            }
            int take = Math.min(end - start, n - copied);
            System.arraycopy(cache, start, buf, copied, take);
            copied += take;
            start += take;
        }
        return copied;
    }
}
```

## 本地复核

Python 3 通过 210 项断言、C++ 通过 0 + 6 组、Java 通过 0 + 6 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
