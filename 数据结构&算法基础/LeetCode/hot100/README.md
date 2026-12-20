# 力扣中国站 Hot 100 · 三语言题解

[官方题单](https://leetcode.cn/studyplan/top-100-liked/) · [同题多解实测](实测对照.md) · [八个优化实例](优化实例.md) · [Python 3 本机对照](本机性能对照.md) · [C++ 与 Java 本机对照](C++与Java本机对照.md) · [验证与复现](复现.md) · [索引与回执](index.json)

按中国站官方顺序收录 17 个主题、100 道题。**100 道题已在 Python 3、C++ 和 Java 下全部通过中国站判题**。每题附输入范围、手推例子、解题思路、正确性分析、复杂度、边界条件和选型建议。可按语言[导出推荐源码](复现.md#export)。快照时间为北京时间 2026-12-18 13:03。

<div align="center">

| 语言 | 通过题数 | 通过实现数 | 有对照的题数 | 时间击败中位数 | 内存击败中位数 | 时间 ≥90% | 时间 100% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Python 3 | 100 | 221 | 100 | 99.95% | 74.42% | 79 | 43 |
| C++ | 100 | 221 | 100 | 100.00% | 93.43% | 84 | 63 |
| Java | 100 | 214 | 100 | 100.00% | 64.37% | 93 | 51 |

</div>

本页收录 656 份通过的源码，共完成 300 组同题、同语言对照。204 组有一版同时取得最高的时间和内存击败率，且至少一项优于每个对手。94 组优先选用时间击败率更高的版本，并保留内存击败率更高的备选。2 组的最高成绩两项均并列。

与基础解相比，155 组选用了其他实现，其中 119 组的时间击败率更高，36 组在时间击败率相同时改善了内存击败率。上表的中位数和达标题数按每题每种语言选出的一份源码统计。可查看[改为内存优先后哪些成绩会变](实测对照.md#priority)。

点击题名查看逐题讲解和每次官方提交。语言栏依次给出**时间击败率 · 内存击败率**，点击数字可以打开选出的源码。评测有波动，100% 仅代表该次成绩，不能证明全局最优。

## 按主题查找

[哈希（3）](#topic-1) · [双指针（4）](#topic-2) · [滑动窗口（2）](#topic-3) · [子串（3）](#topic-4) · [普通数组（5）](#topic-5) · [矩阵（4）](#topic-6) · [链表（14）](#topic-7) · [二叉树（15）](#topic-8) · [图论（4）](#topic-9) · [回溯（8）](#topic-10) · [二分查找（6）](#topic-11) · [栈（5）](#topic-12) · [堆（3）](#topic-13) · [贪心算法（4）](#topic-14) · [动态规划（10）](#topic-15) · [多维动态规划（5）](#topic-16) · [技巧（5）](#topic-17)

<a id="topic-1"></a>

## 1. 哈希

<div align="center">

| 顺序 | 题目 | 难度 | Python 3 | C++ | Java |
| --- | --- | --- | --- | --- | --- |
| 1 | [1. 两数之和](1/README.md) | 简单 | [100.00% · 55.34%](1/main.py) | [100.00% · 69.87%](1/alternative.cpp) | [99.86% · 75.23%](1/Alternative.java) |
| 2 | [49. 字母异位词分组](49/README.md) | 中等 | [67.98% · 35.34%](49/variant.py) | [97.67% · 99.46%](49/extended.cpp) | [99.77% · 40.88%](49/Solution.java) |
| 3 | [128. 最长连续序列](128/README.md) | 中等 | [99.74% · 97.55%](128/extended.py) | [99.95% · 92.66%](128/extended.cpp) | [99.92% · 93.15%](128/Extended.java) |

</div>

<a id="topic-2"></a>

## 2. 双指针

<div align="center">

| 顺序 | 题目 | 难度 | Python 3 | C++ | Java |
| --- | --- | --- | --- | --- | --- |
| 4 | [283. 移动零](283/README.md) | 简单 | [87.39% · 79.14%](283/alternative.py) | [100.00% · 88.49%](283/alternative.cpp) | [99.89% · 38.15%](283/Solution.java) |
| 5 | [11. 盛最多水的容器](11/README.md) | 中等 | [98.66% · 83.39%](11/main.py) | [100.00% · 93.56%](11/solution.cpp) | [99.96% · 36.33%](11/Solution.java) |
| 6 | [15. 三数之和](15/README.md) | 中等 | [99.97% · 5.01%](15/alternative.py) | [99.92% · 12.74%](15/extended.cpp) | [93.21% · 49.44%](15/Solution.java) |
| 7 | [42. 接雨水](42/README.md) | 困难 | [98.97% · 58.77%](42/variant.py) | [100.00% · 88.81%](42/solution.cpp) | [86.31% · 93.72%](42/Alternative.java) |

</div>

<a id="topic-3"></a>

## 3. 滑动窗口

<div align="center">

| 顺序 | 题目 | 难度 | Python 3 | C++ | Java |
| --- | --- | --- | --- | --- | --- |
| 8 | [3. 无重复字符的最长子串](3/README.md) | 中等 | [99.96% · 41.52%](3/main.py) | [95.79% · 86.12%](3/solution.cpp) | [99.55% · 47.26%](3/Solution.java) |
| 9 | [438. 找到字符串中所有字母异位词](438/README.md) | 中等 | [96.15% · 42.91%](438/variant.py) | [83.88% · 98.66%](438/solution.cpp) | [94.43% · 55.41%](438/Alternative.java) |

</div>

<a id="topic-4"></a>

## 4. 子串

<div align="center">

| 顺序 | 题目 | 难度 | Python 3 | C++ | Java |
| --- | --- | --- | --- | --- | --- |
| 10 | [560. 和为 K 的子数组](560/README.md) | 中等 | [97.00% · 72.42%](560/main.py) | [99.9952% · 86.16%](560/alternative.cpp) | [100.00% · 5.01%](560/Alternative.java) |
| 11 | [239. 滑动窗口最大值](239/README.md) | 困难 | [100.00% · 71.66%](239/extended.py) | [93.97% · 24.52%](239/alternative.cpp) | [98.94% · 44.66%](239/Solution.java) |
| 12 | [76. 最小覆盖子串](76/README.md) | 困难 | [100.00% · 98.66%](76/alternative.py) | [85.83% · 92.90%](76/solution.cpp) | [95.14% · 97.79%](76/Solution.java) |

</div>

<a id="topic-5"></a>

## 5. 普通数组

<div align="center">

| 顺序 | 题目 | 难度 | Python 3 | C++ | Java |
| --- | --- | --- | --- | --- | --- |
| 13 | [53. 最大子数组和](53/README.md) | 中等 | [98.74% · 95.69%](53/main.py) | [100.00% · 94.07%](53/solution.cpp) | [100.00% · 89.82%](53/Solution.java) |
| 14 | [56. 合并区间](56/README.md) | 中等 | [90.40% · 76.34%](56/alternative.py) | [94.99% · 29.20%](56/alternative.cpp) | [100.00% · 74.48%](56/Alternative.java) |
| 15 | [189. 轮转数组](189/README.md) | 中等 | [99.95% · 30.60%](189/extended.py) | [83.22% · 27.36%](189/solution.cpp) | [98.50% · 54.26%](189/Alternative.java) |
| 16 | [238. 除了自身以外数组的乘积](238/README.md) | 中等 | [77.33% · 64.12%](238/extended.py) | [62.13% · 99.97%](238/alternative.cpp) | [88.49% · 44.76%](238/Solution.java) |
| 17 | [41. 缺失的第一个正数](41/README.md) | 困难 | [50.15% · 26.22%](41/alternative.py) | [100.00% · 47.48%](41/alternative.cpp) | [59.08% · 49.60%](41/Alternative.java) |

</div>

<a id="topic-6"></a>

## 6. 矩阵

<div align="center">

| 顺序 | 题目 | 难度 | Python 3 | C++ | Java |
| --- | --- | --- | --- | --- | --- |
| 18 | [73. 矩阵置零](73/README.md) | 中等 | [93.31% · 28.39%](73/variant.py) | [100.00% · 99.06%](73/solution.cpp) | [99.87% · 20.92%](73/Solution.java) |
| 19 | [54. 螺旋矩阵](54/README.md) | 中等 | [100.00% · 99.49%](54/alternative.py) | [100.00% · 85.89%](54/alternative.cpp) | [100.00% · 59.03%](54/Solution.java) |
| 20 | [48. 旋转图像](48/README.md) | 中等 | [100.00% · 84.95%](48/main.py) | [100.00% · 100.00%](48/solution.cpp) | [100.00% · 80.29%](48/Alternative.java) |
| 21 | [240. 搜索二维矩阵 II](240/README.md) | 中等 | [53.49% · 5.86%](240/variant.py) | [98.39% · 45.58%](240/solution.cpp) | [100.00% · 43.01%](240/Alternative.java) |

</div>

<a id="topic-7"></a>

## 7. 链表

<div align="center">

| 顺序 | 题目 | 难度 | Python 3 | C++ | Java |
| --- | --- | --- | --- | --- | --- |
| 22 | [160. 相交链表](160/README.md) | 简单 | [69.86% · 9.88%](160/main.py) | [82.49% · 49.23%](160/extended.cpp) | [100.00% · 71.31%](160/Solution.java) |
| 23 | [206. 反转链表](206/README.md) | 简单 | [100.00% · 14.39%](206/alternative.py) | [100.00% · 99.99%](206/solution.cpp) | [100.00% · 52.32%](206/Alternative.java) |
| 24 | [234. 回文链表](234/README.md) | 简单 | [82.62% · 14.16%](234/variant.py) | [82.74% · 48.95%](234/solution.cpp) | [99.99% · 41.40%](234/Alternative.java) |
| 25 | [141. 环形链表](141/README.md) | 简单 | [86.83% · 62.76%](141/main.py) | [78.21% · 36.31%](141/solution.cpp) | [100.00% · 73.48%](141/Solution.java) |
| 26 | [142. 环形链表 II](142/README.md) | 中等 | [67.41% · 66.62%](142/main.py) | [81.93% · 42.60%](142/solution.cpp) | [100.00% · 85.15%](142/Alternative.java) |
| 27 | [21. 合并两个有序链表](21/README.md) | 简单 | [100.00% · 85.48%](21/main.py) | [100.00% · 99.82%](21/solution.cpp) | [100.00% · 85.78%](21/Solution.java) |
| 28 | [2. 两数相加](2/README.md) | 中等 | [77.77% · 65.66%](2/extended.py) | [100.00% · 59.82%](2/solution.cpp) | [100.00% · 82.84%](2/Alternative.java) |
| 29 | [19. 删除链表的倒数第 N 个结点](19/README.md) | 中等 | [100.00% · 46.55%](19/main.py) | [100.00% · 98.36%](19/solution.cpp) | [100.00% · 47.46%](19/Solution.java) |
| 30 | [24. 两两交换链表中的节点](24/README.md) | 中等 | [100.00% · 77.16%](24/alternative.py) | [100.00% · 87.99%](24/solution.cpp) | [100.00% · 90.28%](24/Alternative.java) |
| 31 | [25. K 个一组翻转链表](25/README.md) | 困难 | [100.00% · 82.95%](25/variant.py) | [100.00% · 71.79%](25/solution.cpp) | [100.00% · 77.81%](25/Solution.java) |
| 32 | [138. 随机链表的复制](138/README.md) | 中等 | [57.91% · 61.10%](138/variant.py) | [62.01% · 95.20%](138/extended.cpp) | [100.00% · 5.53%](138/Solution.java) |
| 33 | [148. 排序链表](148/README.md) | 中等 | [95.55% · 14.30%](148/alternative.py) | [99.85% · 99.23%](148/extended.cpp) | [99.79% · 13.07%](148/Alternative.java) |
| 34 | [23. 合并 K 个升序链表](23/README.md) | 困难 | [98.83% · 42.87%](23/extended.py) | [76.24% · 99.54%](23/solution.cpp) | [99.98% · 23.00%](23/Solution.java) |
| 35 | [146. LRU 缓存](146/README.md) | 中等 | [85.36% · 42.42%](146/alternative.py) | [96.14% · 99.30%](146/extended.cpp) | [99.70% · 22.11%](146/Alternative.java) |

</div>

<a id="topic-8"></a>

## 8. 二叉树

<div align="center">

| 顺序 | 题目 | 难度 | Python 3 | C++ | Java |
| --- | --- | --- | --- | --- | --- |
| 36 | [94. 二叉树的中序遍历](94/README.md) | 简单 | [100.00% · 50.26%](94/variant.py) | [100.00% · 99.93%](94/solution.cpp) | [100.00% · 85.65%](94/Solution.java) |
| 37 | [104. 二叉树的最大深度](104/README.md) | 简单 | [100.00% · 94.39%](104/main.py) | [100.00% · 98.12%](104/solution.cpp) | [100.00% · 37.31%](104/Alternative.java) |
| 38 | [226. 翻转二叉树](226/README.md) | 简单 | [100.00% · 96.11%](226/variant.py) | [100.00% · 90.53%](226/solution.cpp) | [100.00% · 66.88%](226/Solution.java) |
| 39 | [101. 对称二叉树](101/README.md) | 简单 | [100.00% · 85.94%](101/main.py) | [100.00% · 64.05%](101/solution.cpp) | [100.00% · 19.67%](101/Solution.java) |
| 40 | [543. 二叉树的直径](543/README.md) | 简单 | [87.61% · 99.98%](543/alternative.py) | [100.00% · 84.88%](543/solution.cpp) | [99.99% · 5.04%](543/Solution.java) |
| 41 | [102. 二叉树的层序遍历](102/README.md) | 中等 | [100.00% · 86.01%](102/alternative.py) | [100.00% · 99.49%](102/alternative.cpp) | [99.98% · 50.78%](102/Solution.java) |
| 42 | [108. 将有序数组转换为二叉搜索树](108/README.md) | 简单 | [100.00% · 34.09%](108/main.py) | [85.24% · 87.86%](108/alternative.cpp) | [100.00% · 75.83%](108/Solution.java) |
| 43 | [98. 验证二叉搜索树](98/README.md) | 中等 | [100.00% · 34.85%](98/alternative.py) | [100.00% · 86.67%](98/solution.cpp) | [100.00% · 41.95%](98/Alternative.java) |
| 44 | [230. 二叉搜索树中第 K 小的元素](230/README.md) | 中等 | [100.00% · 11.13%](230/main.py) | [100.00% · 98.45%](230/solution.cpp) | [100.00% · 19.93%](230/Alternative.java) |
| 45 | [199. 二叉树的右视图](199/README.md) | 中等 | [100.00% · 99.62%](199/main.py) | [100.00% · 96.98%](199/solution.cpp) | [100.00% · 78.34%](199/Alternative.java) |
| 46 | [114. 二叉树展开为链表](114/README.md) | 中等 | [100.00% · 88.50%](114/main.py) | [100.00% · 76.79%](114/solution.cpp) | [100.00% · 20.55%](114/Solution.java) |
| 47 | [105. 从前序与中序遍历序列构造二叉树](105/README.md) | 中等 | [90.62% · 98.89%](105/variant.py) | [100.00% · 99.81%](105/solution.cpp) | [99.11% · 91.96%](105/Solution.java) |
| 48 | [437. 路径总和 III](437/README.md) | 中等 | [94.69% · 79.37%](437/variant.py) | [100.00% · 98.83%](437/alternative.cpp) | [100.00% · 13.59%](437/Extended.java) |
| 49 | [236. 二叉树的最近公共祖先](236/README.md) | 中等 | [54.41% · 98.23%](236/main.py) | [64.98% · 99.78%](236/extended.cpp) | [99.80% · 99.62%](236/Alternative.java) |
| 50 | [124. 二叉树中的最大路径和](124/README.md) | 困难 | [93.14% · 67.77%](124/alternative.py) | [100.00% · 99.83%](124/focused.cpp) | [99.22% · 5.01%](124/Solution.java) |

</div>

<a id="topic-9"></a>

## 9. 图论

<div align="center">

| 顺序 | 题目 | 难度 | Python 3 | C++ | Java |
| --- | --- | --- | --- | --- | --- |
| 51 | [200. 岛屿数量](200/README.md) | 中等 | [96.83% · 99.21%](200/main.py) | [87.61% · 93.25%](200/alternative.cpp) | [96.02% · 87.27%](200/Alternative.java) |
| 52 | [994. 腐烂的橘子](994/README.md) | 中等 | [80.51% · 33.81%](994/variant.py) | [100.00% · 93.26%](994/extended.cpp) | [100.00% · 99.71%](994/Alternative.java) |
| 53 | [207. 课程表](207/README.md) | 中等 | [86.41% · 97.24%](207/main.py) | [100.00% · 98.20%](207/alternative.cpp) | [99.95% · 98.97%](207/Solution.java) |
| 54 | [208. 实现 Trie (前缀树)](208/README.md) | 中等 | [97.81% · 92.86%](208/main.py) | [97.65% · 96.59%](208/solution.cpp) | [60.25% · 97.93%](208/Focused.java) |

</div>

<a id="topic-10"></a>

## 10. 回溯

<div align="center">

| 顺序 | 题目 | 难度 | Python 3 | C++ | Java |
| --- | --- | --- | --- | --- | --- |
| 55 | [46. 全排列](46/README.md) | 中等 | [100.00% · 88.43%](46/variant.py) | [100.00% · 99.78%](46/solution.cpp) | [100.00% · 42.09%](46/Solution.java) |
| 56 | [78. 子集](78/README.md) | 中等 | [100.00% · 52.67%](78/alternative.py) | [100.00% · 94.89%](78/solution.cpp) | [48.26% · 98.34%](78/Extended.java) |
| 57 | [17. 电话号码的字母组合](17/README.md) | 中等 | [100.00% · 99.81%](17/variant.py) | [100.00% · 96.25%](17/solution.cpp) | [100.00% · 68.48%](17/Alternative.java) |
| 58 | [39. 组合总和](39/README.md) | 中等 | [92.46% · 76.21%](39/main.py) | [100.00% · 92.43%](39/solution.cpp) | [100.00% · 82.90%](39/Extended.java) |
| 59 | [22. 括号生成](22/README.md) | 中等 | [100.00% · 82.01%](22/main.py) | [100.00% · 99.40%](22/extended.cpp) | [100.00% · 81.48%](22/Solution.java) |
| 60 | [79. 单词搜索](79/README.md) | 中等 | [100.00% · 49.19%](79/main.py) | [100.00% · 78.75%](79/solution.cpp) | [100.00% · 40.94%](79/Solution.java) |
| 61 | [131. 分割回文串](131/README.md) | 中等 | [99.88% · 5.25%](131/variant.py) | [94.66% · 99.90%](131/alternative.cpp) | [99.85% · 99.98%](131/Extended.java) |
| 62 | [51. N 皇后](51/README.md) | 困难 | [99.96% · 99.75%](51/variant.py) | [100.00% · 81.16%](51/alternative.cpp) | [100.00% · 99.63%](51/Solution.java) |

</div>

<a id="topic-11"></a>

## 11. 二分查找

<div align="center">

| 顺序 | 题目 | 难度 | Python 3 | C++ | Java |
| --- | --- | --- | --- | --- | --- |
| 63 | [35. 搜索插入位置](35/README.md) | 简单 | [100.00% · 83.57%](35/variant.py) | [100.00% · 96.80%](35/solution.cpp) | [100.00% · 59.93%](35/Alternative.java) |
| 64 | [74. 搜索二维矩阵](74/README.md) | 中等 | [100.00% · 82.55%](74/main.py) | [100.00% · 98.65%](74/solution.cpp) | [100.00% · 27.82%](74/Solution.java) |
| 65 | [34. 在排序数组中查找元素的第一个和最后一个位置](34/README.md) | 中等 | [100.00% · 68.51%](34/variant.py) | [100.00% · 99.33%](34/alternative.cpp) | [100.00% · 43.22%](34/Alternative.java) |
| 66 | [33. 搜索旋转排序数组](33/README.md) | 中等 | [100.00% · 82.65%](33/main.py) | [100.00% · 97.47%](33/alternative.cpp) | [100.00% · 93.37%](33/Alternative.java) |
| 67 | [153. 寻找旋转排序数组中的最小值](153/README.md) | 中等 | [100.00% · 77.18%](153/variant.py) | [100.00% · 90.94%](153/solution.cpp) | [100.00% · 57.59%](153/Alternative.java) |
| 68 | [4. 寻找两个正序数组的中位数](4/README.md) | 困难 | [100.00% · 27.37%](4/main.py) | [100.00% · 73.63%](4/solution.cpp) | [100.00% · 93.60%](4/Solution.java) |

</div>

<a id="topic-12"></a>

## 12. 栈

<div align="center">

| 顺序 | 题目 | 难度 | Python 3 | C++ | Java |
| --- | --- | --- | --- | --- | --- |
| 69 | [20. 有效的括号](20/README.md) | 简单 | [100.00% · 83.63%](20/alternative.py) | [100.00% · 99.78%](20/solution.cpp) | [99.85% · 99.47%](20/Solution.java) |
| 70 | [155. 最小栈](155/README.md) | 中等 | [75.27% · 59.32%](155/main.py) | [91.68% · 23.80%](155/alternative.cpp) | [99.99% · 24.94%](155/Alternative.java) |
| 71 | [394. 字符串解码](394/README.md) | 中等 | [100.00% · 32.89%](394/main.py) | [100.00% · 93.29%](394/alternative.cpp) | [88.55% · 14.05%](394/Solution.java) |
| 72 | [739. 每日温度](739/README.md) | 中等 | [99.93% · 95.01%](739/variant.py) | [96.66% · 98.28%](739/solution.cpp) | [100.00% · 52.67%](739/Alternative.java) |
| 73 | [84. 柱状图中最大的矩形](84/README.md) | 困难 | [99.98% · 97.29%](84/alternative.py) | [95.99% · 49.90%](84/solution.cpp) | [99.96% · 97.85%](84/Alternative.java) |

</div>

<a id="topic-13"></a>

## 13. 堆

<div align="center">

| 顺序 | 题目 | 难度 | Python 3 | C++ | Java |
| --- | --- | --- | --- | --- | --- |
| 74 | [215. 数组中的第K个最大元素](215/README.md) | 中等 | [99.88% · 26.13%](215/main.py) | [96.07% · 40.32%](215/alternative.cpp) | [99.93% · 76.53%](215/Solution.java) |
| 75 | [347. 前 K 个高频元素](347/README.md) | 中等 | [85.76% · 53.01%](347/variant.py) | [79.72% · 99.36%](347/alternative.cpp) | [100.00% · 99.70%](347/Alternative.java) |
| 76 | [295. 数据流的中位数](295/README.md) | 困难 | [93.43% · 15.96%](295/main.py) | [80.80% · 5.01%](295/extended.cpp) | [99.83% · 5.47%](295/Extended.java) |

</div>

<a id="topic-14"></a>

## 14. 贪心算法

<div align="center">

| 顺序 | 题目 | 难度 | Python 3 | C++ | Java |
| --- | --- | --- | --- | --- | --- |
| 77 | [121. 买卖股票的最佳时机](121/README.md) | 简单 | [96.74% · 92.83%](121/main.py) | [100.00% · 94.16%](121/solution.cpp) | [100.00% · 57.79%](121/Solution.java) |
| 78 | [55. 跳跃游戏](55/README.md) | 中等 | [98.25% · 8.73%](55/alternative.py) | [100.00% · 77.67%](55/alternative.cpp) | [100.00% · 17.27%](55/Solution.java) |
| 79 | [45. 跳跃游戏 II](45/README.md) | 中等 | [92.07% · 46.49%](45/main.py) | [100.00% · 99.95%](45/solution.cpp) | [99.81% · 85.60%](45/Alternative.java) |
| 80 | [763. 划分字母区间](763/README.md) | 中等 | [95.08% · 72.62%](763/alternative.py) | [100.00% · 99.76%](763/alternative.cpp) | [82.37% · 98.97%](763/Extended.java) |

</div>

<a id="topic-15"></a>

## 15. 动态规划

<div align="center">

| 顺序 | 题目 | 难度 | Python 3 | C++ | Java |
| --- | --- | --- | --- | --- | --- |
| 81 | [70. 爬楼梯](70/README.md) | 简单 | [100.00% · 98.92%](70/main.py) | [100.00% · 70.49%](70/alternative.cpp) | [100.00% · 49.04%](70/Solution.java) |
| 82 | [118. 杨辉三角](118/README.md) | 简单 | [100.00% · 84.22%](118/main.py) | [100.00% · 30.87%](118/solution.cpp) | [99.89% · 29.28%](118/Solution.java) |
| 83 | [198. 打家劫舍](198/README.md) | 中等 | [100.00% · 99.78%](198/variant.py) | [100.00% · 98.33%](198/alternative.cpp) | [100.00% · 91.56%](198/Alternative.java) |
| 84 | [279. 完全平方数](279/README.md) | 中等 | [100.00% · 52.91%](279/main.py) | [100.00% · 99.97%](279/alternative.cpp) | [100.00% · 98.70%](279/Alternative.java) |
| 85 | [322. 零钱兑换](322/README.md) | 中等 | [100.00% · 63.05%](322/variant.py) | [96.02% · 93.82%](322/solution.cpp) | [98.80% · 65.22%](322/Solution.java) |
| 86 | [139. 单词拆分](139/README.md) | 中等 | [100.00% · 82.25%](139/main.py) | [100.00% · 89.49%](139/solution.cpp) | [99.90% · 92.30%](139/Solution.java) |
| 87 | [300. 最长递增子序列](300/README.md) | 中等 | [92.53% · 58.53%](300/main.py) | [100.00% · 99.76%](300/alternative.cpp) | [99.86% · 9.20%](300/Solution.java) |
| 88 | [152. 乘积最大子数组](152/README.md) | 中等 | [97.48% · 87.06%](152/variant.py) | [100.00% · 71.26%](152/alternative.cpp) | [99.60% · 63.52%](152/Alternative.java) |
| 89 | [416. 分割等和子集](416/README.md) | 中等 | [100.00% · 84.29%](416/variant.py) | [99.62% · 61.53%](416/solution.cpp) | [99.97% · 81.38%](416/Solution.java) |
| 90 | [32. 最长有效括号](32/README.md) | 困难 | [78.52% · 80.29%](32/variant.py) | [100.00% · 88.63%](32/extended.cpp) | [99.93% · 69.08%](32/Extended.java) |

</div>

<a id="topic-16"></a>

## 16. 多维动态规划

<div align="center">

| 顺序 | 题目 | 难度 | Python 3 | C++ | Java |
| --- | --- | --- | --- | --- | --- |
| 91 | [62. 不同路径](62/README.md) | 中等 | [100.00% · 58.29%](62/main.py) | [100.00% · 99.96%](62/solution.cpp) | [100.00% · 72.47%](62/Alternative.java) |
| 92 | [64. 最小路径和](64/README.md) | 中等 | [96.14% · 84.16%](64/alternative.py) | [100.00% · 100.00%](64/solution.cpp) | [96.90% · 25.60%](64/Alternative.java) |
| 93 | [5. 最长回文子串](5/README.md) | 中等 | [99.13% · 89.36%](5/variant.py) | [98.89% · 92.54%](5/alternative.cpp) | [97.33% · 81.82%](5/Alternative.java) |
| 94 | [1143. 最长公共子序列](1143/README.md) | 中等 | [99.98% · 98.69%](1143/main.py) | [99.97% · 99.62%](1143/alternative.cpp) | [100.00% · 98.70%](1143/Alternative.java) |
| 95 | [72. 编辑距离](72/README.md) | 中等 | [99.99% · 94.11%](72/variant.py) | [97.98% · 98.31%](72/alternative.cpp) | [99.69% · 95.71%](72/Alternative.java) |

</div>

<a id="topic-17"></a>

## 17. 技巧

<div align="center">

| 顺序 | 题目 | 难度 | Python 3 | C++ | Java |
| --- | --- | --- | --- | --- | --- |
| 96 | [136. 只出现一次的数字](136/README.md) | 简单 | [67.71% · 54.56%](136/main.py) | [100.00% · 99.99%](136/alternative.cpp) | [99.88% · 90.78%](136/Solution.java) |
| 97 | [169. 多数元素](169/README.md) | 简单 | [82.59% · 32.73%](169/variant.py) | [100.00% · 94.62%](169/alternative.cpp) | [100.00% · 5.00%](169/Solution.java) |
| 98 | [75. 颜色分类](75/README.md) | 中等 | [100.00% · 98.62%](75/main.py) | [100.00% · 77.40%](75/solution.cpp) | [100.00% · 70.52%](75/Solution.java) |
| 99 | [31. 下一个排列](31/README.md) | 中等 | [100.00% · 78.36%](31/main.py) | [100.00% · 80.94%](31/solution.cpp) | [100.00% · 51.53%](31/Alternative.java) |
| 100 | [287. 寻找重复数](287/README.md) | 中等 | [99.95% · 33.58%](287/extended.py) | [80.14% · 90.67%](287/extended.cpp) | [97.23% · 59.63%](287/Solution.java) |

</div>
