"""ROC/PR and simple metric chart from measured numeric curves."""
from PySide6.QtCore import QRectF,QPointF,Qt
from PySide6.QtGui import QPainter,QColor,QPen,QFont
from PySide6.QtWidgets import QWidget
from ml_report import curves
COLORS=['#78a6f2','#f1b878','#64dcc9','#ce9cf1']
class CurvePlot(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(220)
        self.kind='ROC'
        try:self.curves=curves()
        except (OSError,ValueError):self.curves={}
    def change(self,kind):self.kind=kind;self.update()
    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(),QColor('#141f32'))
        p.setFont(QFont('Segoe UI',9))
        r=QRectF(55,20,max(90,self.width()-250),max(85,self.height()-65))
        p.setPen(QColor('#b1c3da'))
        for i in range(6):
            v=i/5;x=r.left()+v*r.width();y=r.bottom()-v*r.height()
            p.setPen(QColor('#2b3b52'));p.drawLine(QPointF(x,r.top()),QPointF(x,r.bottom()));p.drawLine(QPointF(r.left(),y),QPointF(r.right(),y))
            p.setPen(QColor('#b1c3da'))
            p.drawText(QRectF(x-14,r.bottom()+2,28,17),Qt.AlignmentFlag.AlignCenter,f'{v:.1f}')
            p.drawText(QRectF(12,y-8,37,16),Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter,f'{v:.1f}')
        p.setPen(QColor('#dce7f1'));p.drawRect(r)
        isroc=self.kind=='ROC'
        p.drawText(QRectF(r.left(),r.bottom()+23,r.width(),17),Qt.AlignmentFlag.AlignCenter,'FPR' if isroc else 'Recall')
        p.drawText(QRectF(r.left(),1,r.width(),16),Qt.AlignmentFlag.AlignCenter,'TPR' if isroc else 'Precision')
        if isroc:
            pen=QPen(QColor('#66788b'));pen.setStyle(Qt.PenStyle.DashLine);p.setPen(pen);p.drawLine(QPointF(r.left(),r.bottom()),QPointF(r.right(),r.top()))
        for i,(name,values) in enumerate(self.curves.items()):
            xs,ys=(values['roc_fpr'],values['roc_tpr']) if isroc else (values['pr_recall'],values['pr_precision'])
            color=QColor(COLORS[i%len(COLORS)]);p.setPen(QPen(color,2))
            points=[QPointF(r.left()+float(x)*r.width(),r.bottom()-float(y)*r.height()) for x,y in zip(xs,ys)]
            for a,b in zip(points,points[1:]):p.drawLine(a,b)
            ly=25+i*25;p.drawLine(QPointF(r.right()+10,ly+8),QPointF(r.right()+27,ly+8))
            p.setPen(QColor('#eaf1fa'));p.drawText(QRectF(r.right()+33,ly,170,21),Qt.AlignmentFlag.AlignVCenter,name)
