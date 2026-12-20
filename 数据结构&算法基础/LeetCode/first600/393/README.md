# 393. UTF-8 编码验证

中等 · 算法 · [原题](https://leetcode.cn/problems/utf-8-validation/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../392/README.md) · [下一题](../394/README.md)

按题设的字节前缀规则，判断整数数组能否拆成合法的一至四字节编码。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/utf-8-validation/submissions/764047392/) | 54/54 | 1 ms | 78.38% | 19.6 MB | 28.38% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按首字节维护剩余延续字节数

没有待配字节时由首字节高位确定长度。还缺延续字节时，只接受最高两位为 10 的值并把剩余数量减一。

### 为什么成立

每个合法首字节唯一指定所需的后续字节数。只要逐个检查延续位并在结尾恰好清零，整段数据就按规则被完整分割。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

题目检查字节前缀结构。结尾仍需延续字节时，即使此前前缀都匹配也须返回假。

### Python 3

```python
class Solution:
    def validUtf8(self, data):
        need = 0
        for b in data:
            if need:
                if b >> 6 != 2:
                    return False
                need -= 1
            elif b < 128:
                continue
            elif b >> 5 == 6:
                need = 1
            elif b >> 4 == 14:
                need = 2
            elif b >> 3 == 30:
                need = 3
            else:
                return False
        return need == 0
```

## C++ 与 Java 的实现细节

首字节决定还需多少个续字节，其间只允许以二进制 10 开头的字节，结束时待接收数必须清零。按题面检查编码结构。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool validUtf8(vector<int>& data) {
        int left = 0;
        for (int x : data) {
            if (left > 0) {
                if ((x >> 6) != 2) return false;
                left--;
            } else if (x < 128)
                continue;
            else if ((x >> 5) == 6)
                left = 1;
            else if ((x >> 4) == 14)
                left = 2;
            else if ((x >> 3) == 30)
                left = 3;
            else
                return false;
        }
        return left == 0;
    }
};
```

### Java

```java
class Solution {
    public boolean validUtf8(int[] data) {
        int left = 0;
        for (int x : data) {
            if (left > 0) {
                if ((x >> 6) != 2) return false;
                left--;
            } else if (x < 128)
                continue;
            else if ((x >> 5) == 6)
                left = 1;
            else if ((x >> 4) == 14)
                left = 2;
            else if ((x >> 3) == 30)
                left = 3;
            else
                return false;
        }
        return left == 0;
    }
}
```

## 本地复核

Python 3 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
