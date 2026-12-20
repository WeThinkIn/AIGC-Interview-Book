# 485. 最大连续 1 的个数

简单 · 算法 · [原题](https://leetcode.cn/problems/max-consecutive-ones/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../484/README.md) · [下一题](../486/README.md)

求二进制数组中最长连续一的长度。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/max-consecutive-ones/submissions/764051944/) | 45/45 | 11 ms | 87.23% | 21.5 MB | 58.42% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 维护连续一的后缀长度

读到一时延长连续后缀，读到零时清零。每次延长后同步更新最大值。

### 为什么成立

当前位置为零时不存在以它结尾的全一段，为一时可将上一位置的最长后缀延长一位。枚举全部右端点即可取到最大值。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

全零数组答案为零。读到一时立即更新，末尾是最长段也不会遗漏。

### Python 3

```python
class Solution:
    def findMaxConsecutiveOnes(self, nums):
        ans = current = 0
        for v in nums:
            if v:
                current += 1
                if current > ans:
                    ans = current
            else:
                current = 0
        return ans
```

## C++ 与 Java 的实现细节

遇到 1 时延长当前连续段，遇到 0 时归零。每次把新的段长与历史纪录比较。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int findMaxConsecutiveOnes(vector<int>& nums) {
        int best = 0, run = 0;
        for (int x : nums) {
            run = x == 1 ? run + 1 : 0;
            best = max(best, run);
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int findMaxConsecutiveOnes(int[] nums) {
        int best = 0, run = 0;
        for (int x : nums) {
            run = x == 1 ? run + 1 : 0;
            best = Math.max(best, run);
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
