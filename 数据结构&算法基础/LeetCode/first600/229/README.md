# 229. 多数元素 II

中等 · 算法 · [原题](https://leetcode.cn/problems/majority-element-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../228/README.md) · [下一题](../230/README.md)

找出出现次数严格超过数组长度三分之一的所有值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/majority-element-ii/submissions/764043016/) | 102/102 | 5 ms | 77.84% | 22 MB | 90.72% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 两名候选的多数投票

保存两名候选及剩余票数。新数与两者都不同时，优先使用空位，若无空位就与两名候选各抵消一票。最终重新统计候选的实际次数。

### 为什么成立

每次抵消都移除三个互不相同的值，真高频值最多损失一票。原先超过三分之一的值在删除后仍超过剩余元素的三分之一，因此必在最终候选中。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

先比较已有候选再填空位，避免两个位置记录同一个值。最后要用实际次数复核。

### Python 3

```python
class Solution:
    def majorityElement(self, nums):
        a = b = None
        p = q = 0
        for x in nums:
            if x == a:
                p += 1
            elif x == b:
                q += 1
            elif not p:
                a, p = x, 1
            elif not q:
                b, q = x, 1
            else:
                p -= 1
                q -= 1
        return [v for v in (a, b) if v is not None and nums.count(v) > len(nums) // 3]
```

## C++ 与 Java 的实现细节

每次抵消三个不同元素，频率超过三分之一的数不可能全部被抵消。最后再数一遍，过滤未达门槛的候选。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<int> majorityElement(vector<int>& nums) {
        int a = 0, b = 1, ca = 0, cb = 0;
        for (int x : nums) {
            if (x == a)
                ca++;
            else if (x == b)
                cb++;
            else if (ca == 0) {
                a = x;
                ca = 1;
            } else if (cb == 0) {
                b = x;
                cb = 1;
            } else {
                ca--;
                cb--;
            }
        }
        ca = cb = 0;
        for (int x : nums) {
            if (x == a)
                ca++;
            else if (x == b)
                cb++;
        }
        vector<int> out;
        if (ca > nums.size() / 3) out.push_back(a);
        if (cb > nums.size() / 3) out.push_back(b);
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> majorityElement(int[] nums) {
        int a = 0, b = 1, ca = 0, cb = 0;
        for (int x : nums) {
            if (x == a)
                ca++;
            else if (x == b)
                cb++;
            else if (ca == 0) {
                a = x;
                ca = 1;
            } else if (cb == 0) {
                b = x;
                cb = 1;
            } else {
                ca--;
                cb--;
            }
        }
        ca = cb = 0;
        for (int x : nums) {
            if (x == a)
                ca++;
            else if (x == b)
                cb++;
        }
        List<Integer> out = new ArrayList<>();
        if (ca > nums.length / 3) out.add(a);
        if (cb > nums.length / 3) out.add(b);
        return out;
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
