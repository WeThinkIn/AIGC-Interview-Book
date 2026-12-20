# 315. 计算右侧小于当前元素的个数

困难 · 算法 · [原题](https://leetcode.cn/problems/count-of-smaller-numbers-after-self/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../314/README.md) · [下一题](../316/README.md)

对每个下标统计其右侧严格小于当前值的元素个数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/count-of-smaller-numbers-after-self/submissions/764044360/) | 66/66 | 561 ms | 97.49% | 36.7 MB | 81.82% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从右往左统计排名前缀

将不同数值升序压缩为从一开始的排名，倒序扫描，用树状数组累计已经遇到的排名频数。每次查询当前排名之前的总数再加入当前值。

### 为什么成立

扫描位置 i 时树中恰好保存右侧元素。离散化保留严格大小关系，因此比当前排名低的前缀频数就是所需答案。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

相同值使用同一排名。查询上界须为当前排名减一。

### Python 3

```python
class Solution:
    def countSmaller(self, nums):
        ordered = sorted(set(nums))
        rank = {v: i for i, v in enumerate(ordered, 1)}
        bit = [0] * (len(ordered) + 1)
        ans = [0] * len(nums)
        for i in range(len(nums) - 1, -1, -1):
            p = rank[nums[i]]
            j = p - 1
            total = 0
            while j:
                total += bit[j]
                j -= j & -j
            ans[i] = total
            while p < len(bit):
                bit[p] += 1
                p += p & -p
        return ans
```

## C++ 与 Java 的实现细节

从右往左把已经出现的值写入树状数组。桶号由题目允许的数值范围平移而来，查询时从当前桶的前一位开始，避开相等的数字。值域大小为 U，时间 O(U+n log U)，辅助空间 O(U)。

### C++

```cpp
class Solution {
public:
    vector<int> countSmaller(vector<int>& nums) {
        vector<int> bit(20002), out(nums.size());
        for (int i = (int)nums.size() - 1; i >= 0; i--) {
            int k = nums[i] + 10001;
            for (int j = k - 1; j; j -= j & -j)
                out[i] += bit[j];
            for (int j = k; j < bit.size(); j += j & -j)
                bit[j]++;
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> countSmaller(int[] nums) {
        int[] bit = new int[20002];
        Integer[] out = new Integer[nums.length];
        for (int i = nums.length - 1; i >= 0; i--) {
            int k = nums[i] + 10001, total = 0;
            for (int j = k - 1; j > 0; j -= j & -j)
                total += bit[j];
            out[i] = total;
            for (int j = k; j < bit.length; j += j & -j)
                bit[j]++;
        }
        return Arrays.asList(out);
    }
}
```

## 本地复核

Python 3 通过 3 + 75 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
