# 158. 用 Read4 读取 N 个字符 II - 多次调用

困难 · 算法 · [原题](https://leetcode.cn/problems/read-n-characters-given-read4-ii-call-multiple-times/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../157/README.md) · [下一题](../159/README.md)

允许连续多次调用读取接口，每次都要从上一次停止的字符处继续。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0100-0199/0158.Read%20N%20Characters%20Given%20read4%20II%20-%20Call%20Multiple%20Times/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 跨调用保留尚未消费的四字符缓冲区

将四格缓冲区、有效长度和下一次读取位置保存在对象中。优先消费剩余部分，全部用完才调用 read4。

### 为什么成立

缓冲区未消费的部分始终紧邻上次交付的最后一个字符，文件游标又恰好指向缓冲区之后。两者衔接不会跳字或重复。

时间复杂度为 `每次 O(n+1)`，辅助空间为 `O(1)`。

### 边界条件

读到文件末尾后再次调用返回零。即使本次只取一个字符，也不能丢弃后面三个。

### Python 3

```python
class Solution:
    def __init__(self):
        self.block = [""] * 4
        self.i = self.size = 0

    def read(self, buf, n):
        wrote = 0
        while wrote < n:
            if self.i == self.size:
                self.size = read4(self.block)
                self.i = 0
                if not self.size:
                    break
            take = min(n - wrote, self.size - self.i)
            buf[wrote : wrote + take] = self.block[self.i : self.i + take]
            self.i += take
            wrote += take
        return wrote
```

## C++ 与 Java 的实现细节

把本次没有读完的字符留在对象中，下一次先消费剩余数据。读游标追上缓冲末尾后才能再次调用 read4。读取 n 个字符用时 O(n)，固定缓冲区占 O(1) 空间。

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

Python 3 通过 1175 项断言、C++ 通过 0 + 6 组、Java 通过 0 + 6 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
